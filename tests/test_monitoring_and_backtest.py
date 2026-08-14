"""PSI drift detection, splits, and the counterfactual backtest arithmetic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.config import CostConfig
from core.schema import DecisionType
from monitoring.psi import DriftMonitor, psi_between, psi_report
from training.splits import entity_overlap, grouped_split, out_of_time_split


# --------------------------------------------------------------------- PSI
def test_psi_is_zero_for_identical_distributions() -> None:
    rng = np.random.default_rng(1)
    values = rng.normal(size=20_000)
    assert psi_between(values, values) == pytest.approx(0.0, abs=1e-9)


def test_psi_grows_with_the_size_of_the_shift() -> None:
    rng = np.random.default_rng(2)
    baseline = rng.normal(size=20_000)
    small = psi_between(baseline, rng.normal(0.1, 1.0, 20_000))
    large = psi_between(baseline, rng.normal(1.5, 1.0, 20_000))
    assert small < 0.1 < large
    assert large > 0.2, "a 1.5-sigma shift must breach the alert threshold"


def test_monitor_alerts_only_after_enough_samples() -> None:
    rng = np.random.default_rng(3)
    baseline = pd.DataFrame({"amount": rng.normal(size=5_000)})
    monitor = DriftMonitor.fit(baseline, ["amount"])
    monitor.min_samples = 500

    for value in rng.normal(size=100):
        monitor.observe({"amount": float(value)})
    assert monitor.compute() == {}, "must not judge drift on 100 observations"

    for value in rng.normal(4.0, 1.0, 2_000):
        monitor.observe({"amount": float(value)})
    assert monitor.alerts(), "a four-sigma shift must alert"


def test_monitor_round_trips_through_disk(tmp_path) -> None:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"amount": rng.lognormal(size=3_000)})
    monitor = DriftMonitor.fit(frame, ["amount"], scores=rng.random(3_000))
    path = monitor.save(tmp_path / "baseline.json")
    restored = DriftMonitor.load(path)
    assert set(restored.baselines) == {"amount", "risk_score"}
    assert restored.baselines["amount"].edges == monitor.baselines["amount"].edges


def test_psi_report_ranks_the_shifted_feature_first() -> None:
    rng = np.random.default_rng(5)
    baseline = pd.DataFrame({"stable": rng.normal(size=8000), "shifted": rng.normal(size=8000)})
    current = pd.DataFrame({"stable": rng.normal(size=8000), "shifted": rng.normal(2.0, 1.0, 8000)})
    report = psi_report(baseline, current, ["stable", "shifted"])
    assert report.iloc[0]["feature"] == "shifted"
    assert report.iloc[0]["status"] == "alert"


# ------------------------------------------------------------------ splits
def test_out_of_time_split_is_ordered_and_disjoint(history: pd.DataFrame) -> None:
    split = out_of_time_split(history)
    timestamps = pd.to_datetime(history["event_ts"], utc=True)
    assert timestamps[split.train].max() <= timestamps[split.validation].min()
    assert timestamps[split.validation].max() <= timestamps[split.test].min()
    assert (split.train & split.validation).sum() == 0
    assert split.train.sum() + split.validation.sum() + split.test.sum() == len(history)


def test_grouped_split_keeps_cards_apart(history: pd.DataFrame) -> None:
    split = grouped_split(history)
    train_cards = set(history.loc[split.train, "card_id"])
    test_cards = set(history.loc[split.test, "card_id"])
    assert train_cards.isdisjoint(test_cards)


def test_entity_overlap_is_reported_not_hidden(history: pd.DataFrame) -> None:
    overlap = entity_overlap(history, out_of_time_split(history))
    assert 0.0 <= overlap["card_id_seen_in_train"] <= 1.0


# ---------------------------------------------------------------- backtest
def test_transition_matrix_accounts_for_every_row() -> None:
    from backtest.harness import transition_matrix

    baseline = np.array(["APPROVE", "APPROVE", "REVIEW", "DECLINE"], dtype=object)
    candidate = np.array(["APPROVE", "REVIEW", "DECLINE", "DECLINE"], dtype=object)
    matrix = transition_matrix(baseline, candidate)
    assert int(matrix.to_numpy().sum()) == 4
    assert matrix.loc["APPROVE", "REVIEW"] == 1
    assert matrix.loc["REVIEW", "DECLINE"] == 1


def test_compare_counts_newly_caught_fraud() -> None:
    from backtest.harness import PolicyRun, compare

    costs = CostConfig.load("configs/costs.yaml")
    frame = pd.DataFrame(
        {
            "is_fraud": [1, 1, 0, 0],
            "amount": [10_000.0, 20_000.0, 5_000.0, 800.0],
            "event_ts": pd.date_range("2025-03-01", periods=4, tz="UTC"),
            "fraud_type": ["card_testing", "account_takeover", None, None],
        }
    )
    approve = np.array([DecisionType.APPROVE.value] * 4, dtype=object)
    candidate_actions = np.array(
        [
            DecisionType.DECLINE.value,
            DecisionType.APPROVE.value,
            DecisionType.DECLINE.value,
            DecisionType.APPROVE.value,
        ],
        dtype=object,
    )
    from policy.threshold import realised_cost

    baseline_run = PolicyRun(
        "v1",
        approve,
        np.zeros(4),
        realised_cost(frame["is_fraud"].to_numpy(), frame["amount"].to_numpy(), approve, costs),
    )
    candidate_run = PolicyRun(
        "v2",
        candidate_actions,
        np.zeros(4),
        realised_cost(
            frame["is_fraud"].to_numpy(), frame["amount"].to_numpy(), candidate_actions, costs
        ),
    )

    payload = compare(frame, baseline_run, candidate_run, costs)
    assert payload["delta"]["additional_fraud_caught"] == 1
    assert payload["delta"]["additional_fraud_value_caught"] == pytest.approx(10_000.0)
    assert payload["delta"]["additional_false_declines"] == 1
    assert payload["delta"]["decisions_changed"] == 2
    assert payload["recommendation"] in {"SHIP", "DO NOT SHIP"}
