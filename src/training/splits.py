"""Out-of-time splitting, and the grouped split used to quantify entity leakage.

Rules of the house:
  * The split is **always** by time.  No shuffling, no k-fold across time.
  * The test window is touched once, at the very end.
  * Because cards recur across windows, we also report a card-grouped split so
    the size of the entity-leakage effect is a number instead of a hand-wave.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy.typing as npt
import pandas as pd


@dataclass(frozen=True)
class SplitBoundaries:
    train_end: pd.Timestamp
    validation_end: pd.Timestamp

    def as_dict(self) -> dict[str, str]:
        return {"train_end": str(self.train_end), "validation_end": str(self.validation_end)}


@dataclass
class Split:
    """Boolean masks over the source frame, in time order."""

    train: npt.NDArray[Any]
    validation: npt.NDArray[Any]
    test: npt.NDArray[Any]
    boundaries: SplitBoundaries

    def masks(self) -> dict[str, npt.NDArray[Any]]:
        return {"train": self.train, "validation": self.validation, "test": self.test}

    def sizes(self) -> dict[str, int]:
        return {name: int(mask.sum()) for name, mask in self.masks().items()}


def out_of_time_split(
    frame: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    time_column: str = "event_ts",
) -> Split:
    """Earliest 70% train, next 15% validation, final 15% test."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("fractions must be in (0, 1)")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train + validation must leave room for a test window")

    timestamps = pd.to_datetime(frame[time_column], utc=True)
    train_end = pd.Timestamp(timestamps.quantile(train_fraction))
    validation_end = pd.Timestamp(timestamps.quantile(train_fraction + validation_fraction))

    train = (timestamps < train_end).to_numpy()
    validation = ((timestamps >= train_end) & (timestamps < validation_end)).to_numpy()
    test = (timestamps >= validation_end).to_numpy()
    return Split(
        train=train,
        validation=validation,
        test=test,
        boundaries=SplitBoundaries(train_end=train_end, validation_end=validation_end),
    )


def _hash_bucket(value: str, buckets: int = 1000) -> int:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % buckets


def grouped_split(
    frame: pd.DataFrame,
    group_column: str = "card_id",
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> Split:
    """Entity-disjoint split: no card appears in more than one window.

    Comparing this against the out-of-time split tells you how much of the
    model's performance comes from having *seen the card before* rather than
    from generalisable signal.
    """
    buckets = frame[group_column].astype(str).map(_hash_bucket).to_numpy()
    train_cut = int(train_fraction * 1000)
    validation_cut = int((train_fraction + validation_fraction) * 1000)
    timestamps = pd.to_datetime(frame["event_ts"], utc=True)
    return Split(
        train=buckets < train_cut,
        validation=(buckets >= train_cut) & (buckets < validation_cut),
        test=buckets >= validation_cut,
        boundaries=SplitBoundaries(train_end=timestamps.max(), validation_end=timestamps.max()),
    )


def entity_overlap(
    frame: pd.DataFrame, split: Split, columns: tuple[str, ...] = ("card_id", "device_id")
) -> dict[str, float]:
    """Share of test entities that were also present in training."""
    report: dict[str, float] = {}
    for column in columns:
        train_values = set(frame.loc[split.train, column].astype(str))
        test_values = frame.loc[split.test, column].astype(str)
        if len(test_values) == 0:  # pragma: no cover
            report[f"{column}_seen_in_train"] = 0.0
            continue
        report[f"{column}_seen_in_train"] = float(test_values.isin(train_values).mean())
    return report


def describe(frame: pd.DataFrame, split: Split) -> dict[str, Mapping[str, float | int | str]]:
    timestamps = pd.to_datetime(frame["event_ts"], utc=True)
    summary: dict[str, Mapping[str, float | int | str]] = {}
    for name, mask in split.masks().items():
        window = frame[mask]
        summary[name] = {
            "rows": int(mask.sum()),
            "fraud": int(window["is_fraud"].sum()),
            "fraud_rate": float(window["is_fraud"].mean()) if len(window) else 0.0,
            "start": str(timestamps[mask].min()),
            "end": str(timestamps[mask].max()),
        }
    return summary
