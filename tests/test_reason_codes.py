"""Reason codes must be stable, ranked, and derived from the model."""

from __future__ import annotations

import numpy as np
import pytest

from features.definitions import get_registry
from policy.reason_codes import (
    EXACT_CODES,
    FALLBACK,
    PREFIX_CODES,
    ReasonCodeEngine,
    all_codes,
    code_for_feature,
    rule_reason_codes,
)
from training.model_io import ModelArtifact


class LinearStub:
    """A model whose contributions are known exactly, so ranking is testable."""

    def __init__(self, weights: np.ndarray) -> None:
        self.coef_ = weights.reshape(1, -1)
        self.feature_importances_ = np.abs(weights)

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        raw = 1.0 / (1.0 + np.exp(-(matrix @ self.coef_[0])))
        return np.column_stack([1.0 - raw, raw])


@pytest.fixture()
def engine() -> ReasonCodeEngine:
    names = get_registry().names
    weights = np.zeros(len(names))
    weights[names.index("card_txn_count_1h")] = 3.0
    weights[names.index("card_amount_zscore_30d")] = 2.0
    weights[names.index("graph_component_fraud_rate")] = 1.0
    weights[names.index("hour_sin")] = -5.0  # a strong *negative* contributor
    artifact = ModelArtifact(
        name="stub", version="1", kind="weights", model=LinearStub(weights), feature_names=names
    )
    return ReasonCodeEngine(artifact, top_k=3, mode="weights")


def test_codes_are_ranked_by_contribution(engine: ReasonCodeEngine) -> None:
    names = engine.artifact.feature_names
    features = dict.fromkeys(names, 0.0)
    features["card_txn_count_1h"] = 10.0
    features["card_amount_zscore_30d"] = 5.0
    features["graph_component_fraud_rate"] = 1.0

    codes = engine.explain(features)
    assert [code.code for code in codes] == ["R07", "R02", "R16"]
    contributions = [code.contribution for code in codes]
    assert contributions == sorted(contributions, reverse=True)


def test_never_more_than_top_k(engine: ReasonCodeEngine) -> None:
    features = dict.fromkeys(engine.artifact.feature_names, 2.0)
    assert len(engine.explain(features)) <= 3


def test_negative_contributors_are_not_reasons_to_decline(engine: ReasonCodeEngine) -> None:
    """A feature pushing the score *down* must never be given as a reason."""
    features = dict.fromkeys(engine.artifact.feature_names, 0.0)
    features["hour_sin"] = 4.0  # weight is negative, so it lowers risk
    codes = engine.explain(features)
    assert all(code.contribution > 0 for code in codes) or codes[0].code == FALLBACK.code


def test_fallback_when_nothing_is_positive(engine: ReasonCodeEngine) -> None:
    features = dict.fromkeys(engine.artifact.feature_names, 0.0)
    codes = engine.explain(features)
    assert len(codes) == 1
    assert codes[0].code == FALLBACK.code


def test_one_line_per_distinct_reason(engine: ReasonCodeEngine) -> None:
    """Three velocity features must not produce three identical R07 lines."""
    features = dict.fromkeys(engine.artifact.feature_names, 0.0)
    for name in ("card_txn_count_1h", "card_txn_count_24h", "card_amount_sum_7d"):
        features[name] = 9.0
    codes = engine.explain(features)
    assert len({code.code for code in codes}) == len(codes)


def test_every_feature_maps_to_a_published_code() -> None:
    published = all_codes()
    for name in get_registry().names:
        assert code_for_feature(name).code in published


def test_code_descriptions_are_customer_readable() -> None:
    for definition in list(EXACT_CODES.values()) + [item for _, item in PREFIX_CODES] + [FALLBACK]:
        assert definition.description[0].isupper()
        assert "_" not in definition.description, "a raw feature name leaked into a code"
        assert len(definition.description) > 15


def test_rule_driven_declines_are_explainable_too() -> None:
    codes = rule_reason_codes(["R001"], {"R001": "Blocklisted card BIN"})
    assert codes[0].code == "RL-R001"
    assert codes[0].description == "Blocklisted card BIN"


def test_lightgbm_path_uses_native_tree_shap() -> None:
    """The hot path must use pred_contrib, not the (much slower) shap package."""
    import lightgbm as lgb

    rng = np.random.default_rng(0)
    names = get_registry().names[:20]
    X = rng.normal(size=(600, len(names)))
    y = (X[:, 0] + rng.normal(0, 0.4, 600) > 0.6).astype(int)
    model = lgb.LGBMClassifier(n_estimators=25, num_leaves=7, verbose=-1).fit(X, y)
    artifact = ModelArtifact(
        name="lgb", version="1", kind="lightgbm", model=model, feature_names=names
    )
    engine = ReasonCodeEngine(artifact, top_k=3)
    assert engine._booster is not None, "did not pick up the native booster"

    contributions = engine.contributions(X[:1])
    assert contributions.shape == (len(names),)
    codes = engine.explain(dict(zip(names, X[0], strict=True)), matrix=X[:1])
    assert 1 <= len(codes) <= 3
