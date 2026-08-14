"""The decision runtime: everything the hot path needs, assembled once.

Champion decides.  Challenger scores the *same* transaction in shadow mode and
is logged but never allowed to affect the outcome -- that is what makes the
comparison in reports/champion_challenger.md an apples-to-apples one.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from core.config import get_settings, resolve_path
from core.logging_setup import get_logger
from core.schema import Decision, DecisionType, StageLatency, Transaction
from features.definitions import get_registry
from features.online import OnlineFeatureStore
from features.store import get_redis
from features.target_encoding import TargetEncodingTable
from monitoring.psi import DriftMonitor
from policy.decision import PolicyConfig, PolicyEngine
from policy.reason_codes import ReasonCodeEngine
from policy.rules import RulesEngine
from policy.threshold import ThresholdPolicy
from serving import metrics
from training.model_io import ModelArtifact

LOG = get_logger(__name__)


@dataclass
class DecisionRecord:
    """What gets logged for every decision (analyst UI, backtest, monitoring)."""

    txn: Transaction
    decision: Decision
    features: dict[str, float]

    def as_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "txn_id": self.txn.txn_id,
            "event_ts": self.txn.event_ts,
            "card_id": self.txn.card_id,
            "merchant_id": self.txn.merchant_id,
            "mcc": self.txn.mcc,
            "amount": self.txn.amount,
            "decision": self.decision.decision.value,
            "risk_score": self.decision.risk_score,
            "shadow_risk_score": self.decision.shadow_risk_score,
            "threshold": self.decision.threshold,
            "amount_band": self.decision.amount_band,
            "decided_by": self.decision.decided_by,
            "rule_hits": ",".join(hit.rule_id for hit in self.decision.rule_hits),
            "reason_codes": ",".join(code.code for code in self.decision.reason_codes),
            "reason_text": " | ".join(code.description for code in self.decision.reason_codes),
            "latency_ms": self.decision.latency.total_ms,
            "is_fraud": self.txn.is_fraud,
            "fraud_type": self.txn.fraud_type.value if self.txn.fraud_type else None,
        }
        return row


@dataclass
class DecisionService:
    """Stateless per-request, stateful across requests (feature store, models)."""

    policy_config: PolicyConfig
    champion: ModelArtifact
    challenger: ModelArtifact | None
    policy: PolicyEngine
    store: OnlineFeatureStore
    reason_engine: ReasonCodeEngine | None
    drift: DriftMonitor
    recent: deque[DecisionRecord] = field(default_factory=lambda: deque(maxlen=5000))

    # ------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        policy_path: str | Path | None = None,
        redis_client: Any | None = None,
    ) -> DecisionService:
        settings = get_settings()
        config = PolicyConfig.load(policy_path or settings.policy_config)
        registry = get_registry()

        champion = ModelArtifact.load(config.champion, settings.models_path)
        challenger = (
            ModelArtifact.load(config.challenger, settings.models_path)
            if config.challenger and config.shadow_enabled
            else None
        )

        client = redis_client if redis_client is not None else get_redis(settings)
        te_path = Path(settings.models_path).parent / "target_encoding.json"
        table = TargetEncodingTable.load(te_path) if te_path.exists() else None
        store = OnlineFeatureStore(client, registry, target_encoding=table)

        rules = RulesEngine.load(config.rules_path)
        unknown = rules.validate(registry.names)
        if unknown:
            raise RuntimeError(f"rules reference unknown names: {unknown}")
        thresholds = ThresholdPolicy.load(resolve_path(config.thresholds_path))
        policy = PolicyEngine(config, rules, thresholds)

        reason_engine = (
            ReasonCodeEngine(champion, top_k=config.reason_code_top_k)
            if config.reason_codes_enabled
            else None
        )
        service = cls(
            policy_config=config,
            champion=champion,
            challenger=challenger,
            policy=policy,
            store=store,
            reason_engine=reason_engine,
            drift=DriftMonitor.from_artifacts(),
        )
        LOG.info("decision_service_ready", **service.info())
        return service

    # ------------------------------------------------------------------
    def decide(self, txn: Transaction, update_store: bool = True) -> DecisionRecord:
        latency = StageLatency()
        started = time.perf_counter()

        mark = time.perf_counter()
        features = self.store.compute(txn)
        latency.feature_fetch_ms = (time.perf_counter() - mark) * 1000.0

        mark = time.perf_counter()
        vector = self.champion.vector(features)
        score = float(self.champion.predict(vector)[0])
        shadow_score: float | None = None
        if self.challenger is not None:
            shadow_vector = (
                vector
                if self.challenger.feature_names == self.champion.feature_names
                else self.challenger.vector(features)
            )
            shadow_score = float(self.challenger.predict(np.nan_to_num(shadow_vector))[0])
        latency.inference_ms = (time.perf_counter() - mark) * 1000.0

        mark = time.perf_counter()
        rule_hits = self.policy.rules.evaluate(txn, features)
        decision = self.policy.decide(
            txn,
            features,
            score,
            shadow_score=shadow_score,
            model_version=f"{self.champion.name}:{self.champion.version}",
            shadow_model_version=(
                f"{self.challenger.name}:{self.challenger.version}" if self.challenger else None
            ),
            rule_hits=rule_hits,
        )
        latency.policy_ms = (time.perf_counter() - mark) * 1000.0

        # Reason codes only where they are needed -- roughly 1-2% of traffic.
        mark = time.perf_counter()
        if self.reason_engine is not None and decision.decision is not DecisionType.APPROVE:
            decision.reason_codes = self.reason_engine.explain(features, matrix=vector)
        latency.reason_codes_ms = (time.perf_counter() - mark) * 1000.0

        latency.total_ms = (time.perf_counter() - started) * 1000.0
        decision.latency = latency

        record = DecisionRecord(txn=txn, decision=decision, features=features)
        self._observe(record)
        if update_store:
            self.update_store(txn)
        return record

    def update_store(self, txn: Transaction) -> None:
        """Fold the transaction into online state.  Runs *after* the response."""
        self.store.update(txn)
        metrics.FEATURE_STORE_UPDATES.inc()

    # ------------------------------------------------------------------
    def _observe(self, record: DecisionRecord) -> None:
        decision = record.decision
        metrics.DECISION_LATENCY.observe(decision.latency.total_ms / 1000.0)
        for stage, value in (
            ("feature_fetch", decision.latency.feature_fetch_ms),
            ("inference", decision.latency.inference_ms),
            ("policy", decision.latency.policy_ms),
            ("reason_codes", decision.latency.reason_codes_ms),
        ):
            metrics.STAGE_LATENCY.labels(stage=stage).observe(value / 1000.0)
        metrics.DECISIONS.labels(
            decision=decision.decision.value,
            decided_by=decision.decided_by.split(":")[0],
            band=decision.amount_band,
        ).inc()
        for hit in decision.rule_hits:
            metrics.RULE_HITS.labels(rule_id=hit.rule_id, action=hit.action).inc()
        metrics.SCORE_HISTOGRAM.labels(model=self.champion.name).observe(decision.risk_score)
        if decision.shadow_risk_score is not None:
            metrics.CHAMPION_CHALLENGER_DELTA.observe(
                decision.risk_score - decision.shadow_risk_score
            )
        self.drift.observe(record.features, decision.risk_score)
        self.recent.append(record)

    # ------------------------------------------------------------------
    def info(self) -> dict[str, Any]:
        payload = self.policy.summary()
        payload.update(
            {
                "champion_version": self.champion.version,
                "challenger_version": self.challenger.version if self.challenger else None,
                "features": len(self.champion.feature_names),
                "reason_codes": self.reason_engine is not None,
                "redis_backend": get_settings().redis_backend,
            }
        )
        return payload

    def recent_rows(self, limit: int = 500) -> list[dict[str, Any]]:
        rows = [record.as_row() for record in list(self.recent)[-limit:]]
        return rows[::-1]

    def prime_from_frame(
        self, frame: Any, limit: int | None = None, align_to_now: bool = True
    ) -> int:
        """Replay history into Redis so the first live transaction has context.

        ``align_to_now`` shifts the stored clock forward so history ends at the
        present moment; without it every window is empty and the model scores
        live traffic as pure cold start.
        """
        from serving.replay import alignment_shift, transactions_from_frame

        shift = alignment_shift(frame) if align_to_now else None
        count = 0
        for txn in transactions_from_frame(frame, limit=limit, time_shift=shift):
            self.store.update(txn)
            count += 1
        LOG.info(
            "online_store_primed",
            transactions=count,
            clock_shift_days=round(shift.total_seconds() / 86400, 1) if shift is not None else 0,
        )
        return count
