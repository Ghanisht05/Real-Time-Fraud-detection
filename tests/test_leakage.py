"""No feature at time t may depend on anything at or after t.

Two independent checks:

1.  **Causal check.**  Mutate the future (blow up amounts, flip labels, inject
    rows) after a cutoff, re-materialise, and assert every feature value for
    rows *before* the cutoff is bit-identical.  If any future information
    leaked backwards, the numbers move.  This catches leaks the eye misses.

2.  **Brute-force check.**  Recompute a sample of features directly from the
    rows that precede each transaction and compare against the pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.time_utils import series_to_epoch_ms, window_ms
from features.definitions import get_registry
from features.offline import OfflineMaterialiser


@pytest.fixture(scope="module")
def materialised(history: pd.DataFrame) -> pd.DataFrame:
    return OfflineMaterialiser().materialise(history).set_index("txn_id")


def test_future_rows_cannot_change_past_features(history: pd.DataFrame) -> None:
    frame = history.sort_values("event_ts", kind="stable").reset_index(drop=True)
    timestamps = pd.to_datetime(frame["event_ts"], utc=True)
    cutoff = timestamps.quantile(0.6)

    baseline = OfflineMaterialiser().materialise(frame).set_index("txn_id")

    # Corrupt everything at or after the cutoff as violently as possible.
    future = timestamps >= cutoff
    mutated = frame.copy()
    mutated.loc[future, "amount"] = mutated.loc[future, "amount"] * 1000.0 + 7.0
    mutated.loc[future, "is_fraud"] = 1 - mutated.loc[future, "is_fraud"]
    mutated.loc[future, "device_id"] = "dev_from_the_future"
    mutated.loc[future, "lat"] = 0.0
    mutated.loc[future, "lon"] = 0.0
    # Make future chargebacks land instantly: a leaky graph feature would
    # immediately pick them up.  Past labels are left alone -- a label landing
    # earlier is legitimately available information, not leakage.
    mutated.loc[future, "label_available_ts"] = mutated.loc[future, "event_ts"]

    perturbed = OfflineMaterialiser().materialise(mutated).set_index("txn_id")

    past_ids = frame.loc[~future.to_numpy(), "txn_id"]
    registry = get_registry()
    offenders: list[str] = []
    for name in registry.names:
        before = baseline.loc[past_ids, name].to_numpy(dtype=float)
        after = perturbed.loc[past_ids, name].to_numpy(dtype=float)
        # Tolerance is float-reassociation width, not a semantic allowance:
        # changing a partition's contents changes DuckDB's summation order.
        # Real leakage moves values by orders of magnitude (amounts x1000).
        if not np.allclose(before, after, rtol=1e-9, atol=1e-9, equal_nan=True):
            worst = float(np.nanmax(np.abs(before - after)))
            offenders.append(f"{name} (max abs delta {worst:.6g})")
    assert not offenders, "features that leak from the future: " + ", ".join(offenders)


def test_no_row_sees_itself(materialised: pd.DataFrame) -> None:
    """The current transaction must never be inside its own window."""
    first_ever = materialised[materialised["card_seconds_since_last_txn"] < 0]
    assert len(first_ever) > 0
    assert (first_ever["card_txn_count_30d"] == 0).all()
    assert (first_ever["card_amount_sum_30d"] == 0).all()
    # A card's first transaction has no distribution to deviate from.
    assert (first_ever["card_amount_zscore_30d"] == 0).all()


def test_velocity_matches_brute_force(history: pd.DataFrame, materialised: pd.DataFrame) -> None:
    """Independent recomputation of the window definition, row by row."""
    registry = get_registry()
    bucket_ms = registry.bucket_seconds * 1000
    frame = history.sort_values("event_ts", kind="stable").reset_index(drop=True)
    frame["ts_ms"] = series_to_epoch_ms(frame["event_ts"])

    rng = np.random.default_rng(11)
    sample = frame.iloc[rng.choice(len(frame), size=60, replace=False)]

    for window in ("1h", "24h"):
        span = window_ms(window)
        for _, row in sample.iterrows():
            bucket = int(row["ts_ms"]) // bucket_ms
            # Left edge snaps to a bucket boundary, right edge is open at t.
            low = (bucket - span // bucket_ms + 1) * bucket_ms
            prior = frame[
                (frame["card_id"] == row["card_id"])
                & (frame["ts_ms"] >= low)
                & (frame["ts_ms"] < int(row["ts_ms"]))
            ]
            expected_count = float(len(prior))
            expected_sum = float(prior["amount"].sum()) if len(prior) else 0.0
            actual = materialised.loc[row["txn_id"]]
            assert actual[f"card_txn_count_{window}"] == pytest.approx(expected_count)
            assert actual[f"card_amount_sum_{window}"] == pytest.approx(expected_sum, rel=1e-9)


def test_fanout_matches_brute_force(history: pd.DataFrame, materialised: pd.DataFrame) -> None:
    frame = history.sort_values("event_ts", kind="stable").reset_index(drop=True)
    frame["ts_ms"] = series_to_epoch_ms(frame["event_ts"])
    span = window_ms("30d")

    rng = np.random.default_rng(23)
    for _, row in frame.iloc[rng.choice(len(frame), size=40, replace=False)].iterrows():
        prior = frame[
            (frame["card_id"] == row["card_id"])
            & (frame["ts_ms"] >= int(row["ts_ms"]) - span)
            & (frame["ts_ms"] < int(row["ts_ms"]))
        ]
        expected = float(prior["merchant_id"].nunique())
        assert materialised.loc[row["txn_id"], "card_distinct_merchant_30d"] == pytest.approx(
            expected
        )


def test_graph_fraud_rate_respects_chargeback_lag(history: pd.DataFrame) -> None:
    """A label that has not landed yet cannot appear in a graph feature."""
    frame = history.sort_values("event_ts", kind="stable").reset_index(drop=True)
    never_landed = frame.copy()
    never_landed["label_available_ts"] = never_landed["event_ts"] + pd.Timedelta(days=3650)

    with_lag = OfflineMaterialiser().materialise(never_landed)
    assert float(with_lag["graph_component_fraud_rate"].abs().max()) == 0.0

    baseline = OfflineMaterialiser().materialise(frame)
    assert float(baseline["graph_component_fraud_rate"].max()) > 0.0
