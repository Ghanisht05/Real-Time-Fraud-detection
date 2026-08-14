"""SHAP-derived adverse-action reason codes.

Every DECLINE or REVIEW carries the top three contributing features mapped to
stable, human-readable codes.  This is not decoration: adverse action notice
requirements are real in consumer credit, and a risk system that cannot say
*why* it declined is not shippable.

Latency tradeoff (measured, see reports/latency.md):
  * TreeSHAP runs through LightGBM's native ``pred_contrib`` path, which is C++
    and costs ~1 ms for one row on this model;
  * it is computed **only for non-approve decisions** (~1-2% of traffic), so
    the amortised cost on the p99 path is negligible;
  * if it ever breaks the budget, ``ReasonCodeEngine(mode="weights")`` falls
    back to a precomputed global-importance ranking, which needs no SHAP call.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from core.schema import ReasonCode
from training.model_io import ModelArtifact


@dataclass(frozen=True)
class CodeDefinition:
    code: str
    description: str


# Feature -> adverse-action code.  Matching is by exact name first, then by the
# ordered prefix table below, so a new velocity feature inherits R07 for free.
EXACT_CODES: dict[str, CodeDefinition] = {
    "amount": CodeDefinition("R01", "Transaction amount unusual for this account"),
    "amount_log": CodeDefinition("R01", "Transaction amount unusual for this account"),
    "is_cross_border": CodeDefinition("R09", "Billing and shipping countries differ"),
    "is_high_risk_mcc": CodeDefinition("R05", "Merchant category associated with elevated risk"),
    "is_new_card": CodeDefinition("R06", "Limited transaction history on this account"),
    "is_night": CodeDefinition("R10", "Transaction outside the account's usual hours"),
    "channel_is_ecom": CodeDefinition("R14", "Card-not-present transaction"),
    "entry_mode_is_keyed": CodeDefinition("R14", "Card details keyed rather than chip or token"),
    "te_merchant_id": CodeDefinition("R04", "Elevated risk associated with this merchant"),
    "te_mcc": CodeDefinition("R05", "Merchant category associated with elevated risk"),
    "te_email_domain": CodeDefinition("R11", "Email domain associated with elevated risk"),
    "te_billing_country": CodeDefinition("R15", "Billing country associated with elevated risk"),
}

PREFIX_CODES: tuple[tuple[str, CodeDefinition], ...] = (
    ("card_amount_zscore", CodeDefinition("R02", "Amount far above this account's normal spend")),
    ("card_amount_ratio", CodeDefinition("R02", "Amount far above this account's normal spend")),
    (
        "card_distinct_merchant",
        CodeDefinition("R12", "Unusual number of merchants contacted recently"),
    ),
    ("card_distinct_device", CodeDefinition("R03", "Multiple devices used on this account")),
    ("card_distinct_ip", CodeDefinition("R13", "Multiple network addresses used on this account")),
    ("card_km", CodeDefinition("R08", "Location inconsistent with recent activity")),
    (
        "card_implied_kmh",
        CodeDefinition("R08", "Travel speed implied by recent activity is impossible"),
    ),
    ("card_seconds_since", CodeDefinition("R07", "Unusual transaction velocity on this account")),
    ("card_", CodeDefinition("R07", "Unusual transaction velocity on this account")),
    (
        "device_distinct_card",
        CodeDefinition("R03", "This device has been seen on several accounts"),
    ),
    ("device_", CodeDefinition("R03", "Unusual activity from this device")),
    ("ip_", CodeDefinition("R13", "Unusual activity from this network address")),
    ("merchant_", CodeDefinition("R04", "Elevated risk associated with this merchant")),
    ("graph_", CodeDefinition("R16", "Account linked to a group with confirmed fraud")),
    ("hour_", CodeDefinition("R10", "Transaction outside the account's usual hours")),
    ("dow_", CodeDefinition("R10", "Transaction outside the account's usual pattern")),
)

FALLBACK = CodeDefinition("R99", "Overall risk score above the approval threshold")


def code_for_feature(name: str) -> CodeDefinition:
    if name in EXACT_CODES:
        return EXACT_CODES[name]
    for prefix, definition in PREFIX_CODES:
        if name.startswith(prefix):
            return definition
    return FALLBACK


def all_codes() -> dict[str, str]:
    """The published code book (goes in the README and the analyst UI)."""
    codes = {definition.code: definition.description for definition in EXACT_CODES.values()}
    codes.update({definition.code: definition.description for _, definition in PREFIX_CODES})
    codes[FALLBACK.code] = FALLBACK.description
    return dict(sorted(codes.items()))


class ReasonCodeEngine:
    """Explains one decision at a time."""

    def __init__(
        self,
        artifact: ModelArtifact,
        top_k: int = 3,
        mode: str = "shap",
    ) -> None:
        self.artifact = artifact
        self.top_k = top_k
        self.mode = mode
        self._booster: Any | None = None
        if mode == "shap" and artifact.kind == "lightgbm":
            # Same single-thread pinning as scoring: TreeSHAP on one row does
            # not benefit from an OpenMP fork/join, it only pays for it.
            self._booster = artifact._serving_booster
        self._global_weights = self._compute_global_weights()

    def _compute_global_weights(self) -> npt.NDArray[Any]:
        importance = getattr(self.artifact.model, "feature_importances_", None)
        if importance is None:
            return np.ones(len(self.artifact.feature_names), dtype=float)
        weights = np.asarray(importance, dtype=float)
        total = weights.sum()
        return weights / total if total > 0 else weights

    def contributions(self, matrix: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Signed per-feature contribution for a single row."""
        if self.mode == "shap":
            if self._booster is not None:
                raw = np.asarray(self._booster.predict(matrix, pred_contrib=True), dtype=float)
                return raw[0, :-1]  # drop the bias term
            pipeline = self.artifact.model
            if self.artifact.kind == "logistic_regression" and hasattr(pipeline, "named_steps"):
                # For a linear model the exact Shapley value of a feature is
                # simply coefficient x (standardised value), so there is no
                # approximation here.
                scaler = pipeline.named_steps["scale"]
                model = pipeline.named_steps["model"]
                scaled = scaler.transform(np.nan_to_num(matrix))
                return np.asarray(model.coef_[0] * scaled[0], dtype=float)
        # Documented fallback (mode="weights", or a model we cannot explain
        # exactly): global importance scaled by the row's own values.  Cheaper
        # than SHAP and needs no model internals.
        return np.asarray(self._global_weights * np.nan_to_num(matrix[0]), dtype=float)

    def explain(
        self,
        features: Mapping[str, float],
        matrix: npt.NDArray[Any] | None = None,
        top_k: int | None = None,
    ) -> list[ReasonCode]:
        top_k = top_k or self.top_k
        vector = matrix if matrix is not None else self.artifact.vector(dict(features))
        contributions = self.contributions(np.nan_to_num(vector))

        order = np.argsort(contributions)[::-1]
        reasons: list[ReasonCode] = []
        seen: set[str] = set()
        for index in order:
            if contributions[index] <= 0:
                break
            name = self.artifact.feature_names[index]
            definition = code_for_feature(name)
            if definition.code in seen:
                continue  # one line per distinct adverse-action reason
            seen.add(definition.code)
            reasons.append(
                ReasonCode(
                    code=definition.code,
                    description=definition.description,
                    feature=name,
                    contribution=float(contributions[index]),
                )
            )
            if len(reasons) >= top_k:
                break

        if not reasons:
            reasons.append(
                ReasonCode(
                    code=FALLBACK.code,
                    description=FALLBACK.description,
                    feature="model_score",
                    contribution=0.0,
                )
            )
        return reasons

    def explain_batch(
        self, matrix: npt.NDArray[Any], top_k: int | None = None
    ) -> list[list[ReasonCode]]:
        return [
            self.explain({}, matrix=matrix[index : index + 1], top_k=top_k)
            for index in range(len(matrix))
        ]


def rule_reason_codes(rule_ids: Sequence[str], descriptions: Mapping[str, str]) -> list[ReasonCode]:
    """Rule hits get their own codes so a rule-driven decline is explainable too."""
    return [
        ReasonCode(
            code=f"RL-{rule_id}",
            description=descriptions.get(rule_id, "Policy rule triggered"),
            feature=f"rule:{rule_id}",
            contribution=1.0,
        )
        for rule_id in rule_ids
    ]
