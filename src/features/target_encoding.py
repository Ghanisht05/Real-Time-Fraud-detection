"""Smoothed target encoding for high-cardinality categoricals.

Two leakage traps are avoided here:

1.  **Future labels.**  The table is fitted only on the training window, and
    only on rows whose chargeback had actually landed by the fit cutoff
    (``label_available_ts <= cutoff``).  A merchant that turns bad in month 3
    must not look bad in month 1.
2.  **Self-encoding.**  Training rows are encoded *out of fold* using an
    expanding time-block scheme: block *k* is encoded from blocks ``0..k-1``
    only.  Standard K-fold OOF would leak future blocks into past rows, which
    is the usual mistake.

The published table (fitted on the whole training window) is what validation,
test and the online path all use, so offline and online agree by construction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class TargetEncodingTable:
    """value -> smoothed fraud rate, per column."""

    prior: float
    smoothing: float
    columns: dict[str, dict[str, float]] = field(default_factory=dict)
    fitted_until: str | None = None
    n_rows: int = 0

    def encode_value(self, column: str, value: str) -> float:
        return self.columns.get(column, {}).get(value, self.prior)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=frame.index)
        for column, mapping in self.columns.items():
            out[f"te_{column}"] = (
                frame[column].astype(str).map(mapping).astype(float).fillna(self.prior)
            )
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "prior": self.prior,
            "smoothing": self.smoothing,
            "columns": self.columns,
            "fitted_until": self.fitted_until,
            "n_rows": self.n_rows,
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> TargetEncodingTable:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            prior=float(payload["prior"]),
            smoothing=float(payload["smoothing"]),
            columns={key: dict(value) for key, value in payload["columns"].items()},
            fitted_until=payload.get("fitted_until"),
            n_rows=int(payload.get("n_rows", 0)),
        )


def _smoothed_rates(
    frame: pd.DataFrame, column: str, prior: float, smoothing: float, min_count: int
) -> dict[str, float]:
    grouped = frame.groupby(frame[column].astype(str))["is_fraud"].agg(["sum", "count"])
    grouped = grouped[grouped["count"] >= min_count]
    encoded = (grouped["sum"] + prior * smoothing) / (grouped["count"] + smoothing)
    return {str(key): float(value) for key, value in encoded.items()}


def _visible_labels(frame: pd.DataFrame, cutoff: datetime | pd.Timestamp) -> pd.DataFrame:
    """Rows whose label had landed by ``cutoff``."""
    if "label_available_ts" not in frame.columns:
        return frame
    available = pd.to_datetime(frame["label_available_ts"], utc=True)
    return frame[available <= pd.Timestamp(cutoff)]


def fit_target_encoding(
    train_frame: pd.DataFrame,
    columns: list[str],
    smoothing: float = 50.0,
    min_count: int = 1,
    cutoff: datetime | pd.Timestamp | None = None,
) -> TargetEncodingTable:
    """Fit the published table on the training window only."""
    cutoff = (
        cutoff if cutoff is not None else pd.to_datetime(train_frame["event_ts"], utc=True).max()
    )
    visible = _visible_labels(train_frame, cutoff)
    prior = float(visible["is_fraud"].mean()) if len(visible) else 0.0
    table = TargetEncodingTable(
        prior=prior,
        smoothing=smoothing,
        fitted_until=str(cutoff),
        n_rows=len(visible),
    )
    for column in columns:
        table.columns[column] = _smoothed_rates(visible, column, prior, smoothing, min_count)
    return table


def out_of_fold_encoding(
    train_frame: pd.DataFrame,
    columns: list[str],
    smoothing: float = 50.0,
    n_time_folds: int = 5,
    min_count: int = 1,
) -> pd.DataFrame:
    """Expanding-window out-of-fold encoding for the training rows.

    Block 0 gets the global prior (nothing precedes it); block *k* is encoded
    from the visible labels of blocks ``0..k-1``.
    """
    frame = train_frame.sort_values("event_ts", kind="stable")
    timestamps = pd.to_datetime(frame["event_ts"], utc=True)
    edges = pd.qcut(timestamps.rank(method="first"), n_time_folds, labels=False)
    encoded = pd.DataFrame(index=frame.index, columns=[f"te_{c}" for c in columns], dtype=float)

    global_prior = float(frame["is_fraud"].mean())
    for block in range(n_time_folds):
        block_mask = edges == block
        if not bool(block_mask.any()):  # pragma: no cover
            continue
        block_start = timestamps[block_mask].min()
        history = frame[edges < block]
        if len(history) == 0:
            for column in columns:
                encoded.loc[block_mask, f"te_{column}"] = global_prior
            continue
        table = fit_target_encoding(history, columns, smoothing, min_count, cutoff=block_start)
        block_frame = frame[block_mask]
        for column in columns:
            mapping = table.columns[column]
            encoded.loc[block_mask, f"te_{column}"] = (
                block_frame[column].astype(str).map(mapping).astype(float).fillna(table.prior)
            )

    return encoded.reindex(train_frame.index).astype(np.float64)
