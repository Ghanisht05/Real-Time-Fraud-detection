"""Population Stability Index: rolling drift detection for features and scores.

PSI compares a live window against the distribution the model was trained on:

    PSI = sum_i (actual_i - expected_i) * ln(actual_i / expected_i)

Convention used here (and everywhere in the industry):
    < 0.10  stable
    0.10-0.25  watch
    > 0.20  alert (configurable; this project alerts at 0.20)

Bin edges come from the *training* window's quantiles and are frozen in
``artifacts/drift_baseline.json``.  Re-binning on live data would hide exactly
the drift the monitor exists to catch.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from core.config import ARTIFACT_DIR
from core.logging_setup import get_logger

LOG = get_logger(__name__)

DEFAULT_ALERT_THRESHOLD = 0.20
EPSILON = 1e-6
BASELINE_FILE = "drift_baseline.json"


def bin_edges(values: npt.NDArray[Any], bins: int = 10) -> npt.NDArray[Any]:
    """Quantile edges with duplicates collapsed (many features are spiky at 0)."""
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(values[np.isfinite(values)], quantiles))
    if len(edges) < 2:
        edges = np.array([edges[0] - 0.5, edges[0] + 0.5]) if len(edges) else np.array([0.0, 1.0])
    edges[0], edges[-1] = -np.inf, np.inf
    return np.asarray(edges, dtype=float)


def proportions(values: npt.NDArray[Any], edges: npt.NDArray[Any]) -> npt.NDArray[Any]:
    counts, _ = np.histogram(values[np.isfinite(values)], bins=edges)
    total = counts.sum()
    if total == 0:  # pragma: no cover
        return np.full(len(counts), 1.0 / max(1, len(counts)))
    return np.asarray(counts / total, dtype=float)


def psi(expected: npt.NDArray[Any], actual: npt.NDArray[Any]) -> float:
    expected = np.clip(expected, EPSILON, None)
    actual = np.clip(actual, EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_between(baseline: npt.NDArray[Any], current: npt.NDArray[Any], bins: int = 10) -> float:
    edges = bin_edges(np.asarray(baseline, dtype=float), bins)
    return psi(
        proportions(np.asarray(baseline, dtype=float), edges),
        proportions(np.asarray(current, dtype=float), edges),
    )


@dataclass
class Baseline:
    """Frozen training-window distribution for one monitored quantity."""

    name: str
    edges: list[float]
    expected: list[float]

    def score(self, values: npt.NDArray[Any]) -> float:
        return psi(np.asarray(self.expected), proportions(values, np.asarray(self.edges)))


@dataclass
class DriftMonitor:
    """Rolling PSI over the last ``window`` scored transactions."""

    baselines: dict[str, Baseline] = field(default_factory=dict)
    window: int = 5000
    min_samples: int = 500
    alert_threshold: float = DEFAULT_ALERT_THRESHOLD
    buffers: dict[str, deque[float]] = field(default_factory=dict)
    alert_state: dict[str, bool] = field(default_factory=dict)

    # -- construction -----------------------------------------------------
    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        feature_names: Sequence[str],
        scores: npt.NDArray[Any] | None = None,
        bins: int = 10,
        window: int = 5000,
        alert_threshold: float = DEFAULT_ALERT_THRESHOLD,
    ) -> DriftMonitor:
        baselines: dict[str, Baseline] = {}
        for name in feature_names:
            values = frame[name].to_numpy(dtype=float)
            edges = bin_edges(values, bins)
            baselines[name] = Baseline(
                name=name, edges=edges.tolist(), expected=proportions(values, edges).tolist()
            )
        if scores is not None:
            edges = bin_edges(np.asarray(scores, dtype=float), bins)
            baselines["risk_score"] = Baseline(
                name="risk_score",
                edges=edges.tolist(),
                expected=proportions(np.asarray(scores, dtype=float), edges).tolist(),
            )
        return cls(baselines=baselines, window=window, alert_threshold=alert_threshold)

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path or ARTIFACT_DIR / BASELINE_FILE)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "window": self.window,
            "min_samples": self.min_samples,
            "alert_threshold": self.alert_threshold,
            "baselines": {
                name: {"edges": item.edges, "expected": item.expected}
                for name, item in self.baselines.items()
            },
        }
        target.write_text(json.dumps(payload), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path | None = None) -> DriftMonitor:
        source = Path(path or ARTIFACT_DIR / BASELINE_FILE)
        payload = json.loads(source.read_text(encoding="utf-8"))
        return cls(
            baselines={
                name: Baseline(name=name, edges=item["edges"], expected=item["expected"])
                for name, item in payload["baselines"].items()
            },
            window=int(payload.get("window", 5000)),
            min_samples=int(payload.get("min_samples", 500)),
            alert_threshold=float(payload.get("alert_threshold", DEFAULT_ALERT_THRESHOLD)),
        )

    @classmethod
    def from_artifacts(cls, path: str | Path | None = None) -> DriftMonitor:
        """Never fail serving because monitoring is unconfigured."""
        source = Path(path or ARTIFACT_DIR / BASELINE_FILE)
        if not source.exists():
            return cls()
        try:
            return cls.load(source)
        except Exception as error:  # pragma: no cover - defensive
            LOG.warning("drift_baseline_unreadable", error=str(error))
            return cls()

    # -- live path --------------------------------------------------------
    def observe(self, features: Mapping[str, float], score: float | None = None) -> None:
        if not self.baselines:
            return
        for name in self.baselines:
            if name == "risk_score":
                continue
            value = features.get(name)
            if value is None:
                continue
            self.buffers.setdefault(name, deque(maxlen=self.window)).append(float(value))
        if score is not None and "risk_score" in self.baselines:
            self.buffers.setdefault("risk_score", deque(maxlen=self.window)).append(float(score))

    def compute(self) -> dict[str, float]:
        result: dict[str, float] = {}
        for name, baseline in self.baselines.items():
            buffer = self.buffers.get(name)
            if buffer is None or len(buffer) < self.min_samples:
                continue
            result[name] = baseline.score(np.fromiter(buffer, dtype=float, count=len(buffer)))
        return result

    def alerts(self) -> dict[str, float]:
        return {
            name: value for name, value in self.compute().items() if value > self.alert_threshold
        }

    def status(self) -> dict[str, Any]:
        values = self.compute()
        return {
            "monitored": len(self.baselines),
            "observations": {name: len(buffer) for name, buffer in self.buffers.items()},
            "psi": values,
            "alerts": {
                name: value for name, value in values.items() if value > self.alert_threshold
            },
            "alert_threshold": self.alert_threshold,
        }


def psi_report(
    baseline: pd.DataFrame,
    current: pd.DataFrame,
    feature_names: Sequence[str],
    bins: int = 10,
) -> pd.DataFrame:
    """Offline PSI table between two windows (used by `make drift`)."""
    rows = []
    for name in feature_names:
        if name not in baseline.columns or name not in current.columns:
            continue
        value = psi_between(
            baseline[name].to_numpy(dtype=float), current[name].to_numpy(dtype=float), bins
        )
        rows.append(
            {
                "feature": name,
                "psi": value,
                "status": "alert"
                if value > DEFAULT_ALERT_THRESHOLD
                else "watch"
                if value > 0.1
                else "stable",
                "baseline_mean": float(baseline[name].mean()),
                "current_mean": float(current[name].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
