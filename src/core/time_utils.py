"""Time helpers shared by the offline and online feature paths.

Both paths must agree bit-for-bit on window boundaries, so window arithmetic
lives here and nowhere else.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

_WINDOW_RE = re.compile(r"^(\d+)([smhdw])$")
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}

MS_PER_SECOND = 1000


def parse_window(window: str) -> timedelta:
    """``"24h"`` -> ``timedelta(hours=24)``.  Raises on anything else."""
    match = _WINDOW_RE.match(window.strip().lower())
    if match is None:
        raise ValueError(f"unparseable window {window!r}; expected e.g. '1h', '7d', '30d'")
    magnitude, unit = int(match.group(1)), match.group(2)
    return timedelta(seconds=magnitude * _UNIT_SECONDS[unit])


def window_seconds(window: str) -> int:
    return int(parse_window(window).total_seconds())


def window_ms(window: str) -> int:
    return window_seconds(window) * MS_PER_SECOND


def to_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def to_ms(value: datetime) -> int:
    return int(to_utc(value).timestamp() * MS_PER_SECOND)


def from_ms(value: int) -> datetime:
    return datetime.fromtimestamp(value / MS_PER_SECOND, tz=UTC)


def series_to_epoch_ms(series: Any) -> Any:
    """Epoch milliseconds for a pandas datetime series, whatever its unit.

    ``.astype("int64")`` is unit-dependent -- DuckDB hands back microsecond
    timestamps while parquet hands back nanoseconds, and dividing by 1e6
    silently yields seconds for one of them.  Always go through this.
    """
    import pandas as pd

    values = pd.to_datetime(series, utc=True)
    return (values - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1ms")


def floor_day(value: datetime) -> datetime:
    value = to_utc(value)
    return value.replace(hour=0, minute=0, second=0, microsecond=0)


def day_index(value: datetime, epoch: datetime) -> int:
    """Whole UTC days between ``epoch`` and ``value`` (floor)."""
    return int((floor_day(value) - floor_day(epoch)).total_seconds() // 86400)
