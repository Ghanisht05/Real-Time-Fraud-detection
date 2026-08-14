"""Unit tests for the pieces the parity test exercises only indirectly."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from tests.test_rules import make_transaction

from core.time_utils import parse_window, series_to_epoch_ms, window_ms
from features.definitions import FeatureKind, get_registry
from features.graph import (
    UnionFind,
    build_snapshot,
    suppress_hubs,
    transaction_edges,
    two_hop_count,
)
from features.online import OnlineFeatureStore, haversine_km
from features.store import new_isolated_redis
from features.target_encoding import fit_target_encoding, out_of_fold_encoding
from simulator.profiles import haversine_km as haversine_numpy


# ------------------------------------------------------------------- windows
def test_window_parsing() -> None:
    assert parse_window("24h") == timedelta(hours=24)
    assert window_ms("7d") == 7 * 86_400_000
    with pytest.raises(ValueError):
        parse_window("fortnight")


def test_epoch_conversion_is_unit_safe() -> None:
    """DuckDB hands back microseconds, parquet nanoseconds; both must agree."""
    stamps = pd.to_datetime(["2025-03-01T00:00:00Z", "2025-03-01T00:00:01Z"])
    nanos = pd.Series(stamps).astype("datetime64[ns, UTC]")
    micros = pd.Series(stamps).astype("datetime64[us, UTC]")
    assert list(series_to_epoch_ms(nanos)) == list(series_to_epoch_ms(micros))


# ------------------------------------------------------------------ registry
def test_registry_is_internally_consistent() -> None:
    registry = get_registry()
    assert len(registry.names) == len(set(registry.names)), "duplicate feature name"
    assert len(registry.names) > 60
    for spec in registry.by_kind(FeatureKind.VELOCITY):
        assert spec.window is not None
        assert registry.buckets_for(spec.window) >= 1


def test_windows_must_divide_the_bucket_size() -> None:
    registry = get_registry()
    with pytest.raises(ValueError):
        registry.buckets_for("7s")  # 7 seconds is not a multiple of 300


# --------------------------------------------------------------------- graph
def test_union_find_tracks_component_size() -> None:
    union_find = UnionFind()
    union_find.union("a", "b")
    union_find.union("b", "c")
    union_find.union("x", "y")
    assert union_find.find("a") == union_find.find("c")
    assert union_find.component_size("a") == 3
    assert union_find.component_size("x") == 2
    assert union_find.find("a") != union_find.find("x")


def test_hub_suppression_drops_over_connected_entities() -> None:
    edges = [(f"c:card{i}", "i:nat_block") for i in range(80)]
    edges.append(("c:cardA", "d:device1"))
    kept, hubs = suppress_hubs(edges, hub_degree_cap=50)
    assert "i:nat_block" in hubs
    assert kept == [("c:cardA", "d:device1")]


def test_networkx_and_unionfind_engines_agree() -> None:
    """The readable reference and the incremental structure must not diverge."""
    rng = np.random.default_rng(17)
    cards = [f"card{index % 40}" for index in range(400)]
    devices = [f"dev{index % 35}" for index in rng.integers(0, 400, 400)]
    emails = [f"em{index % 38}" for index in rng.integers(0, 400, 400)]
    ips = [f"ip{index % 30}" for index in rng.integers(0, 400, 400)]
    edges = transaction_edges(cards, devices, emails, ips)
    txn_counts = dict.fromkeys(set(cards), 3)
    fraud_counts = dict.fromkeys(list(set(cards))[:5], 1)

    union = build_snapshot(edges, txn_counts, fraud_counts, engine="unionfind")
    networkx = build_snapshot(edges, txn_counts, fraud_counts, engine="networkx")
    assert set(union) == set(networkx)
    for card in union:
        assert union[card].component_size == networkx[card].component_size
        assert union[card].two_hop_count == networkx[card].two_hop_count
        assert union[card].component_fraud_rate == pytest.approx(
            networkx[card].component_fraud_rate
        )


def test_two_hop_counts_peers_not_self() -> None:
    adjacency = {
        "c:a": {"d:1"},
        "c:b": {"d:1"},
        "c:c": {"d:1"},
        "d:1": {"c:a", "c:b", "c:c"},
    }
    assert two_hop_count("c:a", adjacency, cap=100) == 2
    assert two_hop_count("c:a", adjacency, cap=1) == 1


# ----------------------------------------------------------------- haversine
def test_haversine_implementations_agree() -> None:
    """The SQL, numpy and pure-python versions all claim to be the same formula."""
    pairs = [(19.076, 72.877, 28.613, 77.209), (12.97, 77.59, 1.352, 103.82), (0.0, 0.0, 0.0, 0.0)]
    for lat1, lon1, lat2, lon2 in pairs:
        assert haversine_km(lat1, lon1, lat2, lon2) == pytest.approx(
            float(haversine_numpy(lat1, lon1, lat2, lon2)), rel=1e-9
        )
    # Mumbai -> Delhi is about 1150 km.
    assert 1100 < haversine_km(19.076, 72.877, 28.613, 77.209) < 1200


# ------------------------------------------------------------ target encoding
def test_target_encoding_only_uses_landed_labels() -> None:
    base = datetime(2025, 1, 1, tzinfo=UTC)
    frame = pd.DataFrame(
        {
            "merchant_id": ["m1"] * 40 + ["m2"] * 40,
            "is_fraud": [1] * 40 + [0] * 40,
            "event_ts": [base + timedelta(hours=index) for index in range(80)],
            # m1's chargebacks land long after the cutoff, so it must look clean.
            "label_available_ts": [base + timedelta(days=400)] * 40
            + [base + timedelta(days=1)] * 40,
        }
    )
    table = fit_target_encoding(
        frame, ["merchant_id"], smoothing=1.0, cutoff=base + timedelta(days=2)
    )
    assert "m1" not in table.columns["merchant_id"], "used a chargeback that had not landed"
    assert "m2" in table.columns["merchant_id"]


def test_out_of_fold_encoding_gives_the_first_block_the_prior() -> None:
    base = datetime(2025, 1, 1, tzinfo=UTC)
    frame = pd.DataFrame(
        {
            "merchant_id": [f"m{index % 4}" for index in range(500)],
            "is_fraud": ([0] * 240 + [1] * 10) * 2,
            "event_ts": [base + timedelta(minutes=index) for index in range(500)],
            "label_available_ts": [base + timedelta(minutes=index) for index in range(500)],
        }
    )
    encoded = out_of_fold_encoding(frame, ["merchant_id"], smoothing=10.0, n_time_folds=5)
    assert encoded["te_merchant_id"].notna().all()
    assert encoded["te_merchant_id"].iloc[:100].nunique() == 1, "first block must get the prior"


# -------------------------------------------------------------- online store
def test_online_store_windows_shift_with_time() -> None:
    registry = get_registry()
    store = OnlineFeatureStore(new_isolated_redis(), registry)
    now = datetime(2025, 3, 1, 12, 0, tzinfo=UTC)

    for index in range(5):
        store.update(
            make_transaction(
                txn_id=f"h{index}", event_ts=now - timedelta(minutes=50 - index * 5), amount=100.0
            )
        )
    features = store.compute(make_transaction(txn_id="probe", event_ts=now, amount=100.0))
    assert features["card_txn_count_1h"] == 5.0
    assert features["card_amount_sum_1h"] == pytest.approx(500.0)
    assert features["card_amount_mean_1h"] == pytest.approx(100.0)

    # Two hours later the same events have fallen out of the 1h window but not 24h.
    later = store.compute(make_transaction(txn_id="probe2", event_ts=now + timedelta(hours=2)))
    assert later["card_txn_count_1h"] == 0.0
    assert later["card_amount_sum_1h"] == 0.0
    assert later["card_txn_count_24h"] == 5.0


def test_online_store_returns_sentinels_with_no_history() -> None:
    store = OnlineFeatureStore(new_isolated_redis(), get_registry())
    features = store.compute(make_transaction(txn_id="cold"))
    assert features["card_seconds_since_last_txn"] == -1.0
    assert features["card_km_since_last_txn"] == -1.0
    assert features["card_implied_kmh_since_last_txn"] == -1.0
    assert features["is_new_card"] == 1.0
    assert features["card_amount_zscore_30d"] == 0.0
    assert features["graph_component_size"] == 1.0


def test_distinct_counts_deduplicate() -> None:
    store = OnlineFeatureStore(new_isolated_redis(), get_registry())
    now = datetime(2025, 3, 1, 12, 0, tzinfo=UTC)
    for index in range(6):
        store.update(
            make_transaction(
                txn_id=f"d{index}",
                event_ts=now - timedelta(minutes=30 - index),
                merchant_id="mch_same" if index < 4 else f"mch_{index}",
            )
        )
    features = store.compute(make_transaction(txn_id="probe", event_ts=now))
    assert features["card_distinct_merchant_30d"] == 3.0  # one repeated + two unique
