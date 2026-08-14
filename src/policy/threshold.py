"""Cost-sensitive threshold selection.

0.5 is not a threshold, it is an accident of the sigmoid.  The operating point
comes from expected value:

    approve, fraud      -> amount x chargeback_multiplier          (loss)
    approve, legit      -> -amount x margin                        (revenue)
    decline, fraud      -> 0                                       (loss avoided)
    decline, legit      -> amount x margin x friction_rate         (lost LTV)
    review,  fraud      -> review_cost + (1-catch) x amount x chargeback_multiplier
    review,  legit      -> review_cost + amount x margin x (friction x fp_friction - 1)

Costs are evaluated against *realised* labels on the validation window, so the
chosen point does not depend on the model's own probability being right -- only
on its ranking plus the calibration that produced it.

Thresholds are fitted **per amount band**: a Rs.500 transaction and a
Rs.5,00,000 transaction should not face the same cutoff, because the cost of
being wrong differs by three orders of magnitude.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from core.config import CostConfig
from core.logging_setup import get_logger
from core.schema import DecisionType

LOG = get_logger(__name__)

# (label, lower bound inclusive, upper bound exclusive)
DEFAULT_BANDS: tuple[tuple[str, float, float], ...] = (
    ("micro", 0.0, 1_000.0),
    ("standard", 1_000.0, 10_000.0),
    ("high", 10_000.0, 100_000.0),
    ("premium", 100_000.0, float("inf")),
)


def band_of(amount: float, bands: Sequence[tuple[str, float, float]] = DEFAULT_BANDS) -> str:
    for label, low, high in bands:
        if low <= amount < high:
            return label
    return bands[-1][0]  # pragma: no cover


def realised_cost(
    y_true: npt.NDArray[Any],
    amounts: npt.NDArray[Any],
    actions: npt.NDArray[Any],
    costs: CostConfig,
) -> npt.NDArray[Any]:
    """Per-transaction cost in currency units, given what actually happened."""
    y_true = np.asarray(y_true).astype(int)
    amounts = np.asarray(amounts, dtype=float)
    cost = np.zeros(len(amounts), dtype=float)

    approve = actions == DecisionType.APPROVE.value
    decline = actions == DecisionType.DECLINE.value
    review = actions == DecisionType.REVIEW.value
    fraud = y_true == 1
    legit = ~fraud

    cost[approve & fraud] = amounts[approve & fraud] * costs.chargeback_multiplier
    cost[approve & legit] = -amounts[approve & legit] * costs.margin

    cost[decline & fraud] = 0.0
    cost[decline & legit] = amounts[decline & legit] * costs.margin * costs.friction_rate

    cost[review & fraud] = costs.review_cost + (
        (1.0 - costs.review_catch_rate) * amounts[review & fraud] * costs.chargeback_multiplier
    )
    cost[review & legit] = costs.review_cost + amounts[review & legit] * costs.margin * (
        costs.friction_rate * costs.review_false_positive_friction - 1.0
    )
    return cost


def actions_for(
    scores: npt.NDArray[Any], review_threshold: float, decline_threshold: float
) -> npt.NDArray[Any]:
    actions = np.full(len(scores), DecisionType.APPROVE.value, dtype=object)
    actions[scores >= review_threshold] = DecisionType.REVIEW.value
    actions[scores >= decline_threshold] = DecisionType.DECLINE.value
    return actions


@dataclass
class BandThreshold:
    band: str
    review_threshold: float
    decline_threshold: float
    expected_cost_per_txn: float
    baseline_cost_per_txn: float
    review_rate: float
    decline_rate: float
    rows: int

    def as_dict(self) -> dict[str, float | str | int]:
        return {
            "band": self.band,
            "review_threshold": self.review_threshold,
            "decline_threshold": self.decline_threshold,
            "expected_cost_per_txn": self.expected_cost_per_txn,
            "baseline_cost_per_txn": self.baseline_cost_per_txn,
            "review_rate": self.review_rate,
            "decline_rate": self.decline_rate,
            "rows": self.rows,
        }


@dataclass
class ThresholdPolicy:
    """The fitted operating point, one pair of cutoffs per amount band."""

    bands: dict[str, BandThreshold] = field(default_factory=dict)
    band_edges: tuple[tuple[str, float, float], ...] = DEFAULT_BANDS
    costs_version: str = "costs.yaml"
    annual_volume: int = 0
    fitted_on: str = ""

    def thresholds_for(self, amount: float) -> tuple[str, float, float]:
        label = band_of(amount, self.band_edges)
        entry = self.bands.get(label)
        if entry is None:  # pragma: no cover - defensive
            return label, 0.5, 0.9
        return label, entry.review_threshold, entry.decline_threshold

    def decide(self, amount: float, score: float) -> tuple[DecisionType, str, float]:
        label, review, decline = self.thresholds_for(amount)
        if score >= decline:
            return DecisionType.DECLINE, label, decline
        if score >= review:
            return DecisionType.REVIEW, label, review
        return DecisionType.APPROVE, label, review

    def as_dict(self) -> dict[str, Any]:
        return {
            "band_edges": [list(edge) for edge in self.band_edges],
            "bands": {name: entry.as_dict() for name, entry in self.bands.items()},
            "costs_version": self.costs_version,
            "annual_volume": self.annual_volume,
            "fitted_on": self.fitted_on,
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> ThresholdPolicy:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            bands={name: BandThreshold(**entry) for name, entry in payload["bands"].items()},
            band_edges=tuple((str(a), float(b), float(c)) for a, b, c in payload["band_edges"]),
            costs_version=payload.get("costs_version", ""),
            annual_volume=int(payload.get("annual_volume", 0)),
            fitted_on=payload.get("fitted_on", ""),
        )


def sweep(
    y_true: npt.NDArray[Any],
    scores: npt.NDArray[Any],
    amounts: npt.NDArray[Any],
    costs: CostConfig,
    review_grid: Sequence[float] | None = None,
    decline_grid: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Expected cost over a grid of (review, decline) cutoffs."""
    review_grid = (
        review_grid if review_grid is not None else np.round(np.linspace(0.02, 0.95, 48), 4)
    )
    decline_grid = (
        decline_grid if decline_grid is not None else np.round(np.linspace(0.05, 0.999, 48), 4)
    )

    rows: list[dict[str, float]] = []
    volume = max(1, len(scores))
    for review_threshold in review_grid:
        for decline_threshold in decline_grid:
            if decline_threshold < review_threshold:
                continue
            actions = actions_for(scores, review_threshold, decline_threshold)
            cost = realised_cost(y_true, amounts, actions, costs)
            review_rate = float((actions == DecisionType.REVIEW.value).mean())
            rows.append(
                {
                    "review_threshold": float(review_threshold),
                    "decline_threshold": float(decline_threshold),
                    "cost_per_txn": float(cost.sum() / volume),
                    "expected_annual_cost": float(cost.sum() / volume * costs.annual_volume),
                    "review_rate": review_rate,
                    "decline_rate": float((actions == DecisionType.DECLINE.value).mean()),
                    "fraud_caught": float(
                        ((actions != DecisionType.APPROVE.value) & (y_true == 1)).mean()
                    ),
                }
            )
    return pd.DataFrame(rows)


def fit_thresholds(
    y_true: npt.NDArray[Any],
    scores: npt.NDArray[Any],
    amounts: npt.NDArray[Any],
    costs: CostConfig,
    bands: Sequence[tuple[str, float, float]] = DEFAULT_BANDS,
    respect_review_capacity: bool = True,
    fitted_on: str = "validation",
) -> tuple[ThresholdPolicy, dict[str, pd.DataFrame]]:
    """Minimise expected cost inside each amount band."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    amounts = np.asarray(amounts, dtype=float)

    policy = ThresholdPolicy(
        band_edges=tuple(bands),
        costs_version=f"chargeback={costs.chargeback_multiplier},friction={costs.friction_rate}",
        annual_volume=costs.annual_volume,
        fitted_on=fitted_on,
    )
    sweeps: dict[str, pd.DataFrame] = {}

    for label, low, high in bands:
        mask = (amounts >= low) & (amounts < high)
        if int(mask.sum()) < 50 or int(y_true[mask].sum()) == 0:
            # Too thin to fit: inherit the widest band that did fit.
            fallback = next(iter(policy.bands.values()), None)
            policy.bands[label] = BandThreshold(
                band=label,
                review_threshold=fallback.review_threshold if fallback else 0.5,
                decline_threshold=fallback.decline_threshold if fallback else 0.9,
                expected_cost_per_txn=0.0,
                baseline_cost_per_txn=0.0,
                review_rate=0.0,
                decline_rate=0.0,
                rows=int(mask.sum()),
            )
            continue

        table = sweep(y_true[mask], scores[mask], amounts[mask], costs)
        sweeps[label] = table
        feasible = table
        if respect_review_capacity:
            capped = table[table["review_rate"] <= costs.review_capacity_rate]
            if len(capped):
                feasible = capped
        best = feasible.loc[feasible["cost_per_txn"].idxmin()]

        approve_all = realised_cost(
            y_true[mask],
            amounts[mask],
            np.full(int(mask.sum()), DecisionType.APPROVE.value, dtype=object),
            costs,
        )
        policy.bands[label] = BandThreshold(
            band=label,
            review_threshold=float(best["review_threshold"]),  # type: ignore[arg-type]
            decline_threshold=float(best["decline_threshold"]),  # type: ignore[arg-type]
            expected_cost_per_txn=float(best["cost_per_txn"]),  # type: ignore[arg-type]
            baseline_cost_per_txn=float(approve_all.mean()),
            review_rate=float(best["review_rate"]),  # type: ignore[arg-type]
            decline_rate=float(best["decline_rate"]),  # type: ignore[arg-type]
            rows=int(mask.sum()),
        )

    LOG.info(
        "thresholds_fitted",
        bands={
            name: (entry.review_threshold, entry.decline_threshold)
            for name, entry in policy.bands.items()
        },
    )
    return policy, sweeps


def apply_policy(
    policy: ThresholdPolicy, scores: npt.NDArray[Any], amounts: npt.NDArray[Any]
) -> npt.NDArray[Any]:
    """Vectorised decisions for a whole window (used by the backtest)."""
    actions = np.full(len(scores), DecisionType.APPROVE.value, dtype=object)
    for label, low, high in policy.band_edges:
        entry = policy.bands.get(label)
        if entry is None:  # pragma: no cover
            continue
        mask = (amounts >= low) & (amounts < high)
        actions[mask & (scores >= entry.review_threshold)] = DecisionType.REVIEW.value
        actions[mask & (scores >= entry.decline_threshold)] = DecisionType.DECLINE.value
    return actions
