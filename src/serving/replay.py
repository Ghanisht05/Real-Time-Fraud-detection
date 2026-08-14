"""Turning stored rows back into ``Transaction`` objects.

Used by the demo (prime the online store), the parity test, the load test and
the backtest, so the conversion lives in exactly one place.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from core.schema import TRANSACTION_COLUMNS, Transaction

_OPTIONAL = {"is_fraud", "fraud_type", "label_available_ts"}


def row_to_transaction(row: Any) -> Transaction:
    payload: dict[str, Any] = {}
    for column in TRANSACTION_COLUMNS:
        if column not in row:
            if column in _OPTIONAL:
                payload[column] = None
                continue
            raise KeyError(f"row is missing required column {column!r}")
        value = row[column]
        if column in _OPTIONAL and (value is None or pd.isna(value)):
            payload[column] = None
        else:
            payload[column] = value
    return Transaction(**payload)


def alignment_shift(frame: pd.DataFrame, now: datetime | None = None) -> pd.Timedelta:
    """How far to move stored history so it ends "just now".

    The demo streams transactions stamped with wall-clock time while the stored
    history ends months earlier.  Replaying it unshifted leaves every velocity
    window empty, so the model scores live traffic as if every card were brand
    new -- out of distribution, and the demo shows nothing.
    """
    latest = pd.to_datetime(frame["event_ts"], utc=True).max()
    reference = pd.Timestamp(now or datetime.now(UTC))
    return reference - latest


def transactions_from_frame(
    frame: pd.DataFrame,
    limit: int | None = None,
    time_shift: pd.Timedelta | None = None,
) -> Iterator[Transaction]:
    """Yield transactions in event-time order, optionally clock-shifted."""
    ordered = frame.sort_values("event_ts", kind="stable")
    if limit is not None:
        ordered = ordered.tail(limit) if limit < 0 else ordered.head(limit)
    if time_shift is not None:
        ordered = ordered.copy()
        ordered["event_ts"] = pd.to_datetime(ordered["event_ts"], utc=True) + time_shift
        if "label_available_ts" in ordered.columns:
            ordered["label_available_ts"] = (
                pd.to_datetime(ordered["label_available_ts"], utc=True) + time_shift
            )
    columns = [column for column in TRANSACTION_COLUMNS if column in ordered.columns]
    for record in ordered[columns].to_dict(orient="records"):
        yield row_to_transaction(record)
