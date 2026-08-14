"""The decision combiner: rules + model score + amount band -> one verdict.

Precedence
----------
1.  Rules are evaluated in priority order.  The first decisive hit is the rule
    verdict (hard declines sit above the trusted-path override on purpose, so
    an allowlist can never release a blocklisted BIN).
2.  The model produces a decision from the amount-banded, cost-optimised
    thresholds.
3.  The final decision is the more severe of the two -- except an explicit
    APPROVE override rule, which wins and is logged as such.

Every override is attributed in ``Decision.decided_by``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.config import get_settings, load_yaml, resolve_path
from core.schema import Decision, DecisionType, ReasonCode, RuleHit, Transaction
from policy.rules import RuleAction, RulesEngine
from policy.threshold import ThresholdPolicy

SEVERITY = {DecisionType.APPROVE: 0, DecisionType.REVIEW: 1, DecisionType.DECLINE: 2}


@dataclass
class PolicyConfig:
    version: str
    champion: str
    challenger: str | None
    thresholds_path: str
    rules_path: str
    shadow_enabled: bool = True
    reason_codes_enabled: bool = True
    reason_code_top_k: int = 3
    # Applied when the model artefact cannot be scored (missing feature, model
    # not loaded).  Fail closed to REVIEW rather than silently approving.
    fallback_decision: DecisionType = DecisionType.REVIEW

    @classmethod
    def load(cls, path: str | Path | None = None) -> PolicyConfig:
        settings = get_settings()
        payload = load_yaml(path or settings.policy_config)
        return cls(
            version=str(payload.get("version", "policy_v0")),
            champion=str(payload["champion"]),
            challenger=payload.get("challenger"),
            thresholds_path=str(payload.get("thresholds", "artifacts/thresholds.json")),
            rules_path=str(payload.get("rules", settings.rules_config)),
            shadow_enabled=bool(payload.get("shadow_enabled", True)),
            reason_codes_enabled=bool(payload.get("reason_codes_enabled", True)),
            reason_code_top_k=int(payload.get("reason_code_top_k", 3)),
            fallback_decision=DecisionType(str(payload.get("fallback_decision", "REVIEW"))),
        )


class PolicyEngine:
    def __init__(
        self,
        config: PolicyConfig,
        rules_engine: RulesEngine | None = None,
        thresholds: ThresholdPolicy | None = None,
    ) -> None:
        self.config = config
        self.rules = rules_engine or RulesEngine.load(config.rules_path)
        self.thresholds = thresholds or ThresholdPolicy.load(resolve_path(config.thresholds_path))
        self._rule_actions = {rule.rule_id: rule.action for rule in self.rules.rules}
        self.rule_descriptions = {rule.rule_id: rule.description for rule in self.rules.rules}

    # ------------------------------------------------------------------
    def decide(
        self,
        txn: Transaction,
        features: Mapping[str, float],
        score: float,
        shadow_score: float | None = None,
        reason_codes: Sequence[ReasonCode] | None = None,
        model_version: str = "unknown",
        shadow_model_version: str | None = None,
        rule_hits: Sequence[RuleHit] | None = None,
    ) -> Decision:
        hits = list(rule_hits if rule_hits is not None else self.rules.evaluate(txn, features))
        rule_decision, rule_id = self.rules.verdict(hits)

        model_decision, band, threshold = self.thresholds.decide(float(txn.amount), float(score))

        final = model_decision
        decided_by = "model"
        if rule_decision is not None and rule_id is not None:
            action = self._rule_actions[rule_id]
            if action is RuleAction.APPROVE:
                # Explicit trusted-path override: wins outright, always logged.
                final = DecisionType.APPROVE
                decided_by = f"rule:{rule_id}"
            elif SEVERITY[rule_decision] > SEVERITY[model_decision]:
                final = rule_decision
                decided_by = f"rule:{rule_id}"

        codes = list(reason_codes or [])
        if final is DecisionType.APPROVE:
            codes = []

        return Decision(
            txn_id=txn.txn_id,
            decision=final,
            risk_score=float(score),
            threshold=float(threshold),
            amount_band=band,
            reason_codes=codes,
            rule_hits=hits,
            policy_version=self.config.version,
            model_version=model_version,
            shadow_model_version=shadow_model_version,
            shadow_risk_score=shadow_score,
            decided_by=decided_by,
        )

    # ------------------------------------------------------------------
    def decide_without_model(self, txn: Transaction, features: Mapping[str, float]) -> Decision:
        """Degraded mode: rules only, model unavailable.  Fails closed."""
        hits = self.rules.evaluate(txn, features)
        rule_decision, rule_id = self.rules.verdict(hits)
        final = rule_decision or self.config.fallback_decision
        return Decision(
            txn_id=txn.txn_id,
            decision=final,
            risk_score=-1.0,
            threshold=-1.0,
            amount_band=self.thresholds.thresholds_for(float(txn.amount))[0],
            rule_hits=hits,
            policy_version=self.config.version,
            model_version="unavailable",
            decided_by=f"rule:{rule_id}" if rule_id else "fallback",
        )

    def summary(self) -> dict[str, Any]:
        return {
            "policy_version": self.config.version,
            "rules_version": self.rules.version,
            "rules": len(self.rules.rules),
            "champion": self.config.champion,
            "challenger": self.config.challenger,
            "bands": {
                name: (entry.review_threshold, entry.decline_threshold)
                for name, entry in self.thresholds.bands.items()
            },
        }
