"""Thresholds, decision combination and reason codes."""

from __future__ import annotations

import numpy as np
import pytest
from tests.test_rules import BASE_FEATURES, make_transaction

from core.config import CostConfig
from core.schema import DecisionType
from policy.decision import PolicyConfig, PolicyEngine
from policy.reason_codes import all_codes, code_for_feature
from policy.rules import RulesEngine
from policy.threshold import (
    DEFAULT_BANDS,
    BandThreshold,
    ThresholdPolicy,
    actions_for,
    apply_policy,
    band_of,
    fit_thresholds,
    realised_cost,
)


@pytest.fixture(scope="module")
def costs() -> CostConfig:
    return CostConfig.load("configs/costs.yaml")


def test_band_boundaries() -> None:
    assert band_of(500.0) == "micro"
    assert band_of(1000.0) == "standard"
    assert band_of(9_999.99) == "standard"
    assert band_of(10_000.0) == "high"
    assert band_of(5_000_000.0) == "premium"


def test_realised_cost_signs(costs: CostConfig) -> None:
    y = np.array([1, 0, 1, 0])
    amounts = np.array([10_000.0, 10_000.0, 10_000.0, 10_000.0])
    approve = realised_cost(y, amounts, np.array(["APPROVE"] * 4, dtype=object), costs)
    # Missed fraud costs the amount plus fees; an approved good txn earns margin.
    assert approve[0] == pytest.approx(10_000.0 * costs.chargeback_multiplier)
    assert approve[1] == pytest.approx(-10_000.0 * costs.margin)

    decline = realised_cost(y, amounts, np.array(["DECLINE"] * 4, dtype=object), costs)
    assert decline[0] == 0.0
    assert decline[1] == pytest.approx(10_000.0 * costs.margin * costs.friction_rate)
    # Declining a good customer must hurt more than approving one earns.
    assert decline[1] > -approve[1]


def test_threshold_fit_beats_approve_everything(costs: CostConfig) -> None:
    rng = np.random.default_rng(3)
    n = 20_000
    y = (rng.random(n) < 0.01).astype(int)
    # A usable but imperfect ranking.
    scores = np.clip(rng.beta(2, 20, n) + y * rng.uniform(0.2, 0.7, n), 0, 1)
    amounts = rng.lognormal(7.5, 1.0, n)

    policy, sweeps = fit_thresholds(y, scores, amounts, costs)
    assert set(policy.bands) == {name for name, _, _ in DEFAULT_BANDS}
    for band in policy.bands.values():
        if band.rows >= 50:
            assert band.expected_cost_per_txn <= band.baseline_cost_per_txn
            assert 0.0 <= band.review_threshold <= band.decline_threshold <= 1.0
    assert sweeps


def test_review_capacity_is_respected(costs: CostConfig) -> None:
    rng = np.random.default_rng(11)
    n = 20_000
    y = (rng.random(n) < 0.02).astype(int)
    scores = np.clip(rng.beta(2, 12, n) + y * 0.5, 0, 1)
    amounts = np.full(n, 5_000.0)
    policy, _ = fit_thresholds(y, scores, amounts, costs)
    band = policy.bands["standard"]
    assert band.review_rate <= costs.review_capacity_rate + 1e-9


def test_actions_and_apply_policy_agree() -> None:
    policy = ThresholdPolicy(
        bands={
            name: BandThreshold(name, 0.3, 0.8, 0.0, 0.0, 0.0, 0.0, 100)
            for name, _, _ in DEFAULT_BANDS
        }
    )
    scores = np.array([0.1, 0.5, 0.9])
    amounts = np.array([500.0, 500.0, 500.0])
    assert list(apply_policy(policy, scores, amounts)) == list(actions_for(scores, 0.3, 0.8))


def _engine() -> PolicyEngine:
    policy = ThresholdPolicy(
        bands={
            name: BandThreshold(name, 0.30, 0.80, 0.0, 0.0, 0.0, 0.0, 100)
            for name, _, _ in DEFAULT_BANDS
        }
    )
    config = PolicyConfig(
        version="test",
        champion="lgbm_v1",
        challenger=None,
        thresholds_path="artifacts/thresholds.json",
        rules_path="configs/rules.yaml",
    )
    return PolicyEngine(config, RulesEngine.load("configs/rules.yaml"), policy)


def test_model_decisions_follow_the_bands() -> None:
    engine = _engine()
    txn = make_transaction(amount=500.0)
    assert engine.decide(txn, BASE_FEATURES, 0.1).decision is DecisionType.APPROVE
    assert engine.decide(txn, BASE_FEATURES, 0.5).decision is DecisionType.REVIEW
    assert engine.decide(txn, BASE_FEATURES, 0.95).decision is DecisionType.DECLINE


def test_rule_escalates_a_low_score() -> None:
    engine = _engine()
    features = {**BASE_FEATURES, "card_txn_count_1h": 20.0}
    decision = engine.decide(make_transaction(amount=500.0), features, 0.01)
    assert decision.decision is DecisionType.DECLINE
    assert decision.decided_by == "rule:R003"
    assert "R003" in {hit.rule_id for hit in decision.rule_hits}


def test_trusted_rule_overrides_the_model_downwards() -> None:
    engine = _engine()
    features = {**BASE_FEATURES, "card_txn_count_30d": 60.0, "card_amount_zscore_30d": 0.2}
    decision = engine.decide(make_transaction(amount=900.0, entry_mode="chip"), features, 0.99)
    assert decision.decision is DecisionType.APPROVE
    assert decision.decided_by == "rule:R100"
    # The override is logged, not hidden.
    assert "R100" in {hit.rule_id for hit in decision.rule_hits}


def test_degraded_mode_fails_closed() -> None:
    engine = _engine()
    decision = engine.decide_without_model(make_transaction(amount=100.0), BASE_FEATURES)
    assert decision.decision is DecisionType.REVIEW
    assert decision.model_version == "unavailable"


def test_approve_carries_no_reason_codes() -> None:
    engine = _engine()
    from core.schema import ReasonCode

    codes = [ReasonCode(code="R01", description="x", feature="amount", contribution=1.0)]
    decision = engine.decide(make_transaction(), BASE_FEATURES, 0.01, reason_codes=codes)
    assert decision.decision is DecisionType.APPROVE
    assert decision.reason_codes == []


def test_reason_code_mapping_covers_every_feature() -> None:
    from features.definitions import get_registry

    codes = all_codes()
    for name in get_registry().names:
        definition = code_for_feature(name)
        assert definition.code in codes
        assert definition.description
