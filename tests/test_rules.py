"""Rules engine: parsing, precedence, and scalar/vector agreement."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from core.schema import DecisionType, Transaction
from features.definitions import get_registry
from policy.rules import RuleConfigError, RulesEngine, parse_condition


def make_transaction(**overrides: object) -> Transaction:
    payload = {
        "txn_id": "t1",
        "event_ts": datetime(2025, 3, 1, 3, 30, tzinfo=UTC),
        "card_id": "card_1",
        "card_bin": "411111",
        "device_id": "dev_1",
        "ip": "10.0.0.1",
        "email_id": "em_1@gmail.com",
        "email_domain": "gmail.com",
        "merchant_id": "mch_1",
        "mcc": "5411",
        "amount": 100.0,
        "billing_country": "IN",
        "shipping_country": "IN",
    }
    payload.update(overrides)
    return Transaction(**payload)


BASE_FEATURES = dict.fromkeys(get_registry().names, 0.0)


def test_rules_file_loads_and_only_references_known_names() -> None:
    engine = RulesEngine.load("configs/rules.yaml")
    assert engine.rules, "no rules loaded"
    assert engine.validate(get_registry().names) == []


def test_blocklisted_bin_declines() -> None:
    engine = RulesEngine.load("configs/rules.yaml")
    txn = make_transaction(card_bin="601199")
    hits = engine.evaluate(txn, BASE_FEATURES)
    assert "R001" in {hit.rule_id for hit in hits}
    assert engine.verdict(hits) == (DecisionType.DECLINE, "R001")


def test_hard_decline_outranks_trusted_override() -> None:
    """An allowlist must never be able to release a blocklisted BIN."""
    engine = RulesEngine.load("configs/rules.yaml")
    txn = make_transaction(card_bin="601199", amount=200.0, entry_mode="chip")
    features = {**BASE_FEATURES, "card_txn_count_30d": 90.0, "card_amount_zscore_30d": 0.1}
    hits = engine.evaluate(txn, features)
    ids = {hit.rule_id for hit in hits}
    assert {"R001", "R100"} <= ids, "both rules should fire for this transaction"
    decision, rule_id = engine.verdict(hits)
    assert (decision, rule_id) == (DecisionType.DECLINE, "R001")


def test_velocity_ceiling_and_impossible_travel() -> None:
    engine = RulesEngine.load("configs/rules.yaml")
    velocity = {**BASE_FEATURES, "card_txn_count_1h": 14.0}
    assert engine.verdict(engine.evaluate(make_transaction(), velocity))[1] == "R003"

    travel = {
        **BASE_FEATURES,
        "card_implied_kmh_since_last_txn": 4200.0,
        "card_seconds_since_last_txn": 1800.0,
        "card_km_since_last_txn": 2100.0,
    }
    assert engine.verdict(engine.evaluate(make_transaction(), travel))[1] == "R002"


def test_flag_rules_never_decide() -> None:
    engine = RulesEngine.load("configs/rules.yaml")
    features = {**BASE_FEATURES, "ip_distinct_card_7d": 9.0}
    hits = engine.evaluate(make_transaction(), features)
    assert "R900" in {hit.rule_id for hit in hits}
    assert engine.verdict(hits) == (None, None)


def test_unknown_feature_raises_rather_than_silently_passing() -> None:
    condition = parse_condition({"feature": "not_a_feature", "op": ">", "value": 1})
    with pytest.raises(RuleConfigError):
        condition.evaluate({"amount": 10.0})


def test_malformed_rule_rejected_at_parse_time() -> None:
    with pytest.raises(RuleConfigError):
        parse_condition({"feature": "amount", "op": "~=", "value": 1})
    with pytest.raises(RuleConfigError):
        parse_condition({"value": 1})


def test_boolean_combinators() -> None:
    condition = parse_condition(
        {
            "any": [
                {"field": "amount", "op": ">", "value": 100},
                {"not": {"field": "mcc", "op": "==", "value": "5411"}},
            ]
        }
    )
    assert condition.evaluate({"amount": 200.0, "mcc": "5411"})
    assert condition.evaluate({"amount": 10.0, "mcc": "7995"})
    assert not condition.evaluate({"amount": 10.0, "mcc": "5411"})


def test_vectorised_evaluation_matches_row_by_row(history: pd.DataFrame) -> None:
    """The backtest uses the vector path; it must agree with the live path."""
    from features.offline import OfflineMaterialiser

    engine = RulesEngine.load("configs/rules.yaml")
    features = OfflineMaterialiser().materialise(history.head(4000))
    vector_hits = engine.evaluate_frame(features)

    registry_names = get_registry().names
    sample = features.sample(120, random_state=7)
    for index, row in sample.iterrows():
        txn = make_transaction(
            txn_id=row["txn_id"],
            event_ts=row["event_ts"],
            card_id=row["card_id"],
            card_bin=row["card_bin"],
            device_id=row["device_id"],
            ip=row["ip"],
            email_id=row["email_id"],
            email_domain=row["email_domain"],
            merchant_id=row["merchant_id"],
            mcc=row["mcc"],
            amount=float(row["amount"]),
            billing_country=row["billing_country"],
            shipping_country=row["shipping_country"],
            channel=row["channel"],
            entry_mode=row["entry_mode"],
        )
        scalar = {
            hit.rule_id for hit in engine.evaluate(txn, {n: float(row[n]) for n in registry_names})
        }
        vector = {
            rule.rule_id for rule in engine.rules if bool(vector_hits.loc[index, rule.rule_id])
        }
        assert scalar == vector, f"row {row['txn_id']}: scalar={scalar} vector={vector}"
