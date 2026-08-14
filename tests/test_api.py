"""The decision service end to end, against a real (in-process) feature store."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from core.schema import DecisionType, Transaction
from features.definitions import get_registry
from features.online import OnlineFeatureStore
from features.store import new_isolated_redis
from monitoring.psi import DriftMonitor
from policy.decision import PolicyConfig, PolicyEngine
from policy.reason_codes import ReasonCodeEngine
from policy.rules import RulesEngine
from policy.threshold import DEFAULT_BANDS, BandThreshold, ThresholdPolicy
from serving import app as app_module
from serving.replay import transactions_from_frame
from serving.runtime import DecisionService
from training.model_io import ModelArtifact


class StubModel:
    """Deterministic stand-in so the API test does not require a trained model."""

    def __init__(self, feature_index: int) -> None:
        self.feature_index = feature_index
        self.feature_importances_ = None

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        # Score rises with card velocity; enough structure to exercise the policy.
        raw = 1.0 / (1.0 + np.exp(-(matrix[:, self.feature_index] - 3.0)))
        return np.column_stack([1.0 - raw, raw])


@pytest.fixture(scope="module")
def service(history: pd.DataFrame) -> DecisionService:
    registry = get_registry()
    names = registry.names
    artifact = ModelArtifact(
        name="stub_champion",
        version="test",
        kind="logistic_regression",
        model=StubModel(names.index("card_txn_count_1h")),
        feature_names=names,
    )
    thresholds = ThresholdPolicy(
        bands={
            name: BandThreshold(name, 0.30, 0.85, 0.0, 0.0, 0.0, 0.0, 100)
            for name, _, _ in DEFAULT_BANDS
        }
    )
    config = PolicyConfig(
        version="policy_test",
        champion="stub_champion",
        challenger=None,
        thresholds_path="artifacts/thresholds.json",
        rules_path="configs/rules.yaml",
    )
    client = new_isolated_redis()
    store = OnlineFeatureStore(client, registry)
    for txn in transactions_from_frame(history.head(3000)):
        store.update(txn)

    return DecisionService(
        policy_config=config,
        champion=artifact,
        challenger=artifact,
        policy=PolicyEngine(config, RulesEngine.load("configs/rules.yaml"), thresholds),
        store=store,
        reason_engine=ReasonCodeEngine(artifact, top_k=3, mode="weights"),
        drift=DriftMonitor(),
    )


@pytest.fixture(scope="module")
def client(service: DecisionService):  # type: ignore[no-untyped-def]
    app_module.set_service(service)
    with TestClient(app_module.app) as test_client:
        yield test_client
    app_module.set_service(None)


def _transaction(**overrides: object) -> Transaction:
    payload = {
        "txn_id": "api_1",
        "event_ts": datetime.now(UTC),
        "card_id": "card_0000001",
        "card_bin": "411111",
        "device_id": "dev_0000001",
        "ip": "10.100.0.1",
        "email_id": "em_0000001@gmail.com",
        "email_domain": "gmail.com",
        "merchant_id": "mch_000001",
        "mcc": "5411",
        "amount": 750.0,
    }
    payload.update(overrides)
    return Transaction(**payload)


def test_healthz_and_readyz(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"


def test_decide_returns_a_decision(client: TestClient) -> None:
    response = client.post("/decide", json=_transaction().model_dump(mode="json"))
    assert response.status_code == 200
    payload = response.json()["decision"]
    assert payload["decision"] in {item.value for item in DecisionType}
    assert 0.0 <= payload["risk_score"] <= 1.0
    assert payload["amount_band"] == "micro"
    assert payload["latency"]["total_ms"] > 0


def test_non_approve_decisions_carry_reason_codes(
    client: TestClient, service: DecisionService
) -> None:
    now = datetime.now(UTC)
    card = "card_0000042"
    # Drive the card's 1h velocity up so the stub model scores it high.
    for index in range(14):
        service.store.update(
            _transaction(
                txn_id=f"burst_{index}",
                card_id=card,
                event_ts=now - timedelta(minutes=30 - index),
                amount=120.0,
            )
        )
    response = client.post(
        "/decide",
        json=_transaction(txn_id="burst_final", card_id=card, amount=140.0).model_dump(mode="json"),
    )
    decision = response.json()["decision"]
    assert decision["decision"] != "APPROVE"
    assert 1 <= len(decision["reason_codes"]) <= 3
    assert all(code["code"] and code["description"] for code in decision["reason_codes"])
    # The velocity ceiling rule should also have fired and be logged.  It is
    # only *attributed* when it is strictly more severe than the model's own
    # verdict -- if the model already declined, the decision stays the model's.
    assert any(hit["rule_id"] == "R003" for hit in decision["rule_hits"])
    assert decision["decided_by"] == "model" or decision["decided_by"].startswith("rule:")


def test_shadow_model_scores_but_never_decides(client: TestClient) -> None:
    response = client.post("/decide", json=_transaction(txn_id="shadow_1").model_dump(mode="json"))
    decision = response.json()["decision"]
    assert decision["shadow_risk_score"] is not None
    assert decision["decided_by"] in {"model"} or decision["decided_by"].startswith("rule:")


def test_blocklisted_bin_is_declined_by_rule(client: TestClient) -> None:
    response = client.post(
        "/decide", json=_transaction(txn_id="blocked", card_bin="601199").model_dump(mode="json")
    )
    decision = response.json()["decision"]
    assert decision["decision"] == "DECLINE"
    assert decision["decided_by"] == "rule:R001"


def test_metrics_and_policy_endpoints(client: TestClient) -> None:
    body = client.get("/metrics").text
    assert "fraud_decision_latency_seconds" in body
    assert "fraud_decisions_total" in body

    policy = client.get("/policy").json()
    assert policy["policy_version"] == "policy_test"
    assert policy["rules"] > 0

    codes = client.get("/reason-codes").json()
    assert "R99" in codes


def test_recent_decisions_feed_the_queue(client: TestClient) -> None:
    rows = client.get("/decisions?limit=10").json()["decisions"]
    assert rows
    assert {"txn_id", "decision", "risk_score", "reason_codes"} <= set(rows[0])


def test_validation_rejects_a_malformed_transaction(client: TestClient) -> None:
    assert client.post("/decide", json={"txn_id": "bad"}).status_code == 422
