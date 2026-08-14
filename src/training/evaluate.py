"""Metrics that answer business questions, not leaderboard questions.

At a 0.5% positive rate, accuracy and plain ROC-AUC are noise.  What a risk
team actually asks:

  * PR-AUC                -- headline discrimination
  * Recall @ 1% review    -- "my team can work 1% of volume; how much fraud
                             does that catch?"
  * Recall @ 0.1% decline -- the same question for hard declines
  * Value detection rate  -- fraud *rupees* stopped / fraud rupees attempted.
                             One blocked Rs.2,00,000 fraud beats fifty Rs.200 ones.
  * Alert-to-fraud ratio  -- how many alerts an analyst works per real fraud
  * Breakdowns by amount decile and merchant category, to show where it fails
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def threshold_at_rate(scores: npt.NDArray[Any], rate: float) -> float:
    """Score of the last transaction inside a ``rate`` capacity budget.

    Note this is the *rank* boundary: with tied scores (isotonic calibration
    produces many) more rows share that score, so applying it as a cutoff can
    flag more than ``rate``.  Metrics use the rank budget; see operating_point.
    """
    if len(scores) == 0:  # pragma: no cover
        return 1.0
    budget = max(1, round(rate * len(scores)))
    return float(np.sort(scores)[::-1][budget - 1])


@dataclass
class OperatingPoint:
    name: str
    rate: float
    threshold: float
    recall: float
    precision: float
    alerts: int
    caught: int
    alert_to_fraud_ratio: float
    value_detection_rate: float

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "name": self.name,
            "rate": self.rate,
            "threshold": self.threshold,
            "recall": self.recall,
            "precision": self.precision,
            "alerts": self.alerts,
            "caught": self.caught,
            "alert_to_fraud_ratio": self.alert_to_fraud_ratio,
            "value_detection_rate": self.value_detection_rate,
        }


def operating_point(
    y_true: npt.NDArray[Any],
    scores: npt.NDArray[Any],
    amounts: npt.NDArray[Any],
    rate: float,
    name: str,
) -> OperatingPoint:
    """Metrics for "the team can work exactly ``rate`` of volume".

    The capacity is a *rank* budget, not a score cutoff.  Isotonic calibration
    maps whole ranges of raw scores onto the same probability, so thresholding
    at a quantile flags every tied row and can silently alert on many times the
    intended volume.  Taking the top-k by score answers the question actually
    being asked.
    """
    count = len(scores)
    budget = max(1, round(rate * count))
    order = np.argsort(scores, kind="stable")[::-1]
    selected = order[:budget]
    flagged = np.zeros(count, dtype=bool)
    flagged[selected] = True
    threshold = float(scores[selected[-1]]) if budget else 1.0
    positives = y_true == 1
    caught = int((flagged & positives).sum())
    total_fraud = int(positives.sum())
    alerts = int(flagged.sum())
    fraud_value = float(amounts[positives].sum())
    caught_value = float(amounts[flagged & positives].sum())
    return OperatingPoint(
        name=name,
        rate=rate,
        threshold=threshold,
        recall=caught / total_fraud if total_fraud else 0.0,
        precision=caught / alerts if alerts else 0.0,
        alerts=alerts,
        caught=caught,
        alert_to_fraud_ratio=alerts / caught if caught else float("inf"),
        value_detection_rate=caught_value / fraud_value if fraud_value else 0.0,
    )


@dataclass
class Evaluation:
    model: str
    window: str
    rows: int
    frauds: int
    fraud_rate: float
    pr_auc: float
    roc_auc: float
    operating_points: list[OperatingPoint] = field(default_factory=list)
    breakdowns: dict[str, pd.DataFrame] = field(default_factory=dict)

    def headline(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "window": self.window,
            "rows": self.rows,
            "frauds": self.frauds,
            "fraud_rate": self.fraud_rate,
            "pr_auc": self.pr_auc,
            "roc_auc": self.roc_auc,
        }
        for point in self.operating_points:
            payload[f"recall@{point.name}"] = point.recall
            payload[f"vdr@{point.name}"] = point.value_detection_rate
            payload[f"alert_to_fraud@{point.name}"] = point.alert_to_fraud_ratio
        return payload


def evaluate(
    y_true: npt.NDArray[Any],
    scores: npt.NDArray[Any],
    amounts: npt.NDArray[Any],
    model: str,
    window: str = "test",
    rates: Mapping[str, float] | None = None,
    groups: Mapping[str, Sequence[Any]] | None = None,
) -> Evaluation:
    rates = rates or {"review_1pct": 0.01, "decline_0.1pct": 0.001}
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    amounts = np.asarray(amounts, dtype=float)

    frauds = int(y_true.sum())
    result = Evaluation(
        model=model,
        window=window,
        rows=len(y_true),
        frauds=frauds,
        fraud_rate=float(y_true.mean()) if len(y_true) else 0.0,
        pr_auc=float(average_precision_score(y_true, scores)) if frauds else 0.0,
        roc_auc=float(roc_auc_score(y_true, scores)) if frauds else 0.0,
        operating_points=[
            operating_point(y_true, scores, amounts, rate, name) for name, rate in rates.items()
        ],
    )

    if groups:
        review_threshold = result.operating_points[0].threshold
        for name, values in groups.items():
            result.breakdowns[name] = breakdown(
                y_true, scores, amounts, np.asarray(values, dtype=object), review_threshold
            )
    result.breakdowns["amount_decile"] = breakdown(
        y_true,
        scores,
        amounts,
        amount_decile_labels(amounts),
        result.operating_points[0].threshold,
    )
    return result


def amount_decile_labels(amounts: npt.NDArray[Any]) -> npt.NDArray[Any]:
    ranks = pd.Series(amounts).rank(method="first", pct=True)
    deciles = np.clip((ranks * 10).astype(int), 0, 9)
    return np.asarray([f"D{value + 1}" for value in deciles], dtype=object)


def breakdown(
    y_true: npt.NDArray[Any],
    scores: npt.NDArray[Any],
    amounts: npt.NDArray[Any],
    groups: npt.NDArray[Any],
    threshold: float,
) -> pd.DataFrame:
    """Precision / recall / value capture per group at a fixed threshold."""
    frame = pd.DataFrame(
        {
            "group": groups,
            "y": y_true,
            "flagged": (scores >= threshold).astype(int),
            "amount": amounts,
        }
    )
    frame["caught_value"] = frame["amount"] * frame["y"] * frame["flagged"]
    frame["fraud_value"] = frame["amount"] * frame["y"]
    grouped = frame.groupby("group", observed=True).agg(
        rows=("y", "size"),
        frauds=("y", "sum"),
        alerts=("flagged", "sum"),
        caught=("caught_value", lambda series: int((series > 0).sum())),
        fraud_value=("fraud_value", "sum"),
        caught_value=("caught_value", "sum"),
    )
    grouped["recall"] = np.where(
        grouped["frauds"] > 0, grouped["caught"] / grouped["frauds"], np.nan
    )
    grouped["precision"] = np.where(
        grouped["alerts"] > 0, grouped["caught"] / grouped["alerts"], np.nan
    )
    grouped["value_detection_rate"] = np.where(
        grouped["fraud_value"] > 0, grouped["caught_value"] / grouped["fraud_value"], np.nan
    )
    return grouped.reset_index()


def pr_curve(
    y_true: npt.NDArray[Any], scores: npt.NDArray[Any], max_points: int = 2000
) -> pd.DataFrame:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    thresholds = np.append(thresholds, 1.0)
    frame = pd.DataFrame({"precision": precision, "recall": recall, "threshold": thresholds})
    if len(frame) > max_points:
        frame = frame.iloc[:: max(1, len(frame) // max_points)].reset_index(drop=True)
    return frame


def lift_table(evaluations: Sequence[Evaluation]) -> pd.DataFrame:
    """Side-by-side comparison used for the rules / model / hybrid table."""
    return pd.DataFrame([item.headline() for item in evaluations])
