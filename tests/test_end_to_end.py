"""One test that runs the whole pipeline on a small world.

Simulator -> offline features -> OOT split -> train -> thresholds -> decide.
It is marked ``slow`` and exists to catch the failures that only appear when
the pieces are wired together, which unit tests by construction cannot.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.config import CostConfig
from core.schema import DecisionType
from features.definitions import get_registry
from features.offline import OfflineMaterialiser
from features.online import OnlineFeatureStore
from features.store import new_isolated_redis
from features.target_encoding import fit_target_encoding
from monitoring.psi import DriftMonitor
from policy.decision import PolicyConfig, PolicyEngine
from policy.reason_codes import ReasonCodeEngine
from policy.rules import RulesEngine
from policy.threshold import apply_policy, fit_thresholds
from serving.replay import transactions_from_frame
from serving.runtime import DecisionService
from training.evaluate import evaluate
from training.pipeline import fit_calibrator, train_lightgbm
from training.splits import out_of_time_split

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def e2e_history(simulator) -> pd.DataFrame:  # type: ignore[no-untyped-def]
    """A longer run than the shared fixture.

    Ten days and 20 test-window frauds is enough to check the wiring but not
    enough for a gradient-boosted model to learn anything, so an assertion on
    model quality would be measuring noise.
    """
    return simulator.generate_history(days=30)


@pytest.fixture(scope="module")
def trained(e2e_history: pd.DataFrame):  # type: ignore[no-untyped-def]
    registry = get_registry()
    split_frame = e2e_history.sort_values("event_ts", kind="stable").reset_index(drop=True)
    boundaries = out_of_time_split(split_frame)
    table = fit_target_encoding(
        split_frame[boundaries.train],
        list(registry.target_encoding_config["columns"]),
        cutoff=boundaries.boundaries.train_end,
    )
    features = OfflineMaterialiser(registry).materialise(split_frame, target_encoding=table)
    features = features.sort_values("ts_ms", kind="stable").reset_index(drop=True)

    split = out_of_time_split(features)
    names = registry.names
    X = np.nan_to_num(features[names].to_numpy(dtype=float))
    y = features["is_fraud"].to_numpy().astype(int)

    artifact = train_lightgbm(
        X[split.train],
        y[split.train],
        X[split.validation],
        y[split.validation],
        names,
        params={"n_estimators": 150, "num_leaves": 31, "min_child_samples": 20},
    )
    artifact.calibrator = fit_calibrator(
        artifact.raw_scores(X[split.validation]), y[split.validation]
    )
    return registry, features, split, artifact, table, X, y


def test_model_learns_something_real(trained) -> None:  # type: ignore[no-untyped-def]
    _, features, split, artifact, _, X, y = trained
    scores = artifact.predict(X[split.test])
    result = evaluate(
        y[split.test], scores, features.loc[split.test, "amount"].to_numpy(), model="lgbm_test"
    )
    # Compare against the base rate, not a fixed number: a random ranker scores
    # PR-AUC == the positive rate, so this asserts real signal without pinning
    # the test to a particular model quality.
    baseline = result.fraud_rate
    assert result.pr_auc > 10 * baseline, (
        f"PR-AUC {result.pr_auc:.4f} is not meaningfully above the {baseline:.4f} base rate"
    )
    assert result.pr_auc < 0.999, "suspiciously perfect - check for leakage"
    assert result.operating_points[0].recall > 0.20


def test_thresholds_beat_approving_everything(trained) -> None:  # type: ignore[no-untyped-def]
    _, features, split, artifact, _, X, y = trained
    costs = CostConfig.load("configs/costs.yaml")
    validation = features[split.validation]
    policy, _ = fit_thresholds(
        y[split.validation],
        artifact.predict(X[split.validation]),
        validation["amount"].to_numpy(dtype=float),
        costs,
    )
    test = features[split.test]
    actions = apply_policy(
        policy, artifact.predict(X[split.test]), test["amount"].to_numpy(dtype=float)
    )
    assert set(actions) <= {item.value for item in DecisionType}
    # Something must be stopped, and most traffic must still go through.
    stopped = (actions != DecisionType.APPROVE.value).mean()
    assert 0.0 < stopped < 0.15, f"stopped {stopped:.2%} of all traffic"


def test_service_decides_and_explains(trained) -> None:  # type: ignore[no-untyped-def]
    registry, features, split, artifact, table, X, y = trained
    costs = CostConfig.load("configs/costs.yaml")
    policy, _ = fit_thresholds(
        y[split.validation],
        artifact.predict(X[split.validation]),
        features.loc[split.validation, "amount"].to_numpy(dtype=float),
        costs,
    )
    config = PolicyConfig(
        version="e2e",
        champion="lgbm",
        challenger=None,
        thresholds_path="artifacts/thresholds.json",
        rules_path="configs/rules.yaml",
    )
    store = OnlineFeatureStore(new_isolated_redis(), registry, target_encoding=table)
    store.publish_target_encoding(table)

    service = DecisionService(
        policy_config=config,
        champion=artifact,
        challenger=artifact,
        policy=PolicyEngine(config, RulesEngine.load("configs/rules.yaml"), policy),
        store=store,
        reason_engine=ReasonCodeEngine(artifact, top_k=3),
        drift=DriftMonitor(),
    )

    ordered = features.sort_values("ts_ms", kind="stable")
    for txn in transactions_from_frame(ordered[split.train]):
        store.update(txn)

    outcomes: list[str] = []
    for txn in list(transactions_from_frame(ordered[split.test]))[:400]:
        record = service.decide(txn)
        outcomes.append(record.decision.decision.value)
        if record.decision.decision is not DecisionType.APPROVE:
            assert record.decision.reason_codes, "a non-approve decision must be explainable"
            assert len(record.decision.reason_codes) <= 3
        assert record.decision.latency.total_ms > 0
        assert record.decision.shadow_risk_score is not None

    assert set(outcomes) <= {item.value for item in DecisionType}
    assert outcomes.count("APPROVE") > len(outcomes) * 0.5, "approving less than half of traffic"
