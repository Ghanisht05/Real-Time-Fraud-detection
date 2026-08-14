"""Offline feature materialiser: DuckDB SQL generated from the registry.

This is the *training* half of the point-in-time contract.  Every windowed
aggregate here is expressed as

    agg(t) = running_total_before_t  -  running_total_at(bucket(t) - W/bucket)

which is O(1) per row per window instead of O(events in window), and is exactly
the arithmetic ``features/online.py`` performs against Redis.  The window's
right edge is open at ``t`` (no row can see itself), the left edge snaps to a
bucket boundary; both paths obey the same rule.

The graph block is materialised separately in Python because it is snapshot
based -- see ``features/graph.py``.
"""

from __future__ import annotations

import time
from collections import Counter, deque
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from core.logging_setup import get_logger
from core.time_utils import series_to_epoch_ms, window_ms
from data.duckdb_io import connect, register_transactions
from features.definitions import ENTITY_ALIAS, FeatureKind, FeatureRegistry, get_registry
from features.graph import DEFAULT_STATS, NodeStats, build_snapshot, transaction_edges
from features.target_encoding import TargetEncodingTable

LOG = get_logger(__name__)

DAY_MS = 86_400_000
EARTH_RADIUS_KM = 6371.0088


def _haversine_sql(lat1: str, lon1: str, lat2: str, lon2: str) -> str:
    """Great-circle distance in km, matching ``simulator.profiles.haversine_km``."""
    return (
        f"2.0 * {EARTH_RADIUS_KM} * asin(sqrt(greatest(0.0, "
        f"pow(sin(radians({lat2} - {lat1}) / 2.0), 2) + "
        f"cos(radians({lat1})) * cos(radians({lat2})) * "
        f"pow(sin(radians({lon2} - {lon1}) / 2.0), 2))))"
    )


class OfflineMaterialiser:
    """Materialise the full feature table over a parquet file or DataFrame."""

    def __init__(
        self,
        registry: FeatureRegistry | None = None,
        connection: duckdb.DuckDBPyConnection | None = None,
    ) -> None:
        self.registry = registry or get_registry()
        self.connection = connection or connect()
        # extract(...) on TIMESTAMPTZ is session-timezone dependent; pin it.
        self.connection.execute("SET TimeZone='UTC'")

    # ------------------------------------------------------------------
    def materialise(
        self,
        source: str | pd.DataFrame,
        target_encoding: TargetEncodingTable | None = None,
        with_graph: bool = True,
        graph_engine: str = "unionfind",
    ) -> pd.DataFrame:
        timings: dict[str, float] = {}

        def stage(name: str, started: float) -> float:
            now = time.perf_counter()
            timings[name] = round(now - started, 2)
            return now

        mark = time.perf_counter()
        register_transactions(self.connection, source, view="txns")
        self._build_base()
        mark = stage("base", mark)

        velocity_tables = {}
        for entity in self.registry.velocity_entities():
            velocity_tables[entity] = self._build_velocity(entity)
            mark = stage(f"velocity_{ENTITY_ALIAS[entity]}", mark)
        fanout_tables = self._build_fanout()
        mark = stage("fanout", mark)
        self._build_recency()
        mark = stage("recency", mark)

        frame = self.connection.execute(self._final_select(velocity_tables, fanout_tables)).df()
        mark = stage("assemble", mark)

        if target_encoding is not None:
            encoded = target_encoding.transform(frame)
            for column in encoded.columns:
                frame[column] = encoded[column].to_numpy()
        else:
            for spec in self.registry.by_kind(FeatureKind.TARGET_ENCODING):
                frame[spec.name] = np.nan

        mark = stage("target_encoding", mark)

        if with_graph:
            graph_frame = materialise_graph_features(frame, self.registry, engine=graph_engine)
            frame = frame.merge(graph_frame, on="txn_id", how="left")
        else:
            for spec in self.registry.by_kind(FeatureKind.GRAPH):
                frame[spec.name] = np.nan
        stage("graph", mark)

        missing = [name for name in self.registry.names if name not in frame.columns]
        if missing:  # pragma: no cover - registry/materialiser drift
            raise RuntimeError(f"offline materialiser produced no value for: {missing}")

        LOG.info(
            "offline_features_materialised",
            rows=len(frame),
            features=len(self.registry.names),
            seconds=timings,
        )
        return frame

    # ------------------------------------------------------------------
    def _build_base(self) -> None:
        bucket_ms = self.registry.bucket_seconds * 1000
        self.connection.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE base AS
            SELECT
                txn_id, event_ts, card_id, card_bin, device_id, ip, email_id, email_domain,
                merchant_id, mcc, amount, currency, billing_country, shipping_country,
                channel, entry_mode, lat, lon, is_fraud, fraud_type, label_available_ts,
                epoch_ms(event_ts) AS ts_ms,
                epoch_ms(event_ts) // {bucket_ms} AS bucket
            FROM txns
            """
        )

    def _build_velocity(self, entity: str) -> str:
        """Cumulative bucket counters + one ASOF lookup per window."""
        alias = ENTITY_ALIAS[entity]
        cum_table = f"cum_{alias}"
        self.connection.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE {cum_table} AS
            WITH per_bucket AS (
                SELECT {entity} AS entity, bucket,
                       COUNT(*) AS n, SUM(amount) AS s, SUM(amount * amount) AS ss
                FROM base GROUP BY 1, 2
            )
            SELECT entity, bucket,
                   SUM(n) OVER w AS cn, SUM(s) OVER w AS cs, SUM(ss) OVER w AS css
            FROM per_bucket
            WINDOW w AS (PARTITION BY entity ORDER BY bucket
                         ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
            """
        )

        # Running totals over every prior row of the same entity.  Excluding the
        # current row is what enforces "no feature may see its own transaction".
        current = f"vel_{alias}_0"
        self.connection.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE {current} AS
            SELECT txn_id, {entity} AS entity, ts_ms, bucket,
                   COALESCE(COUNT(*) OVER w, 0) AS n_prior,
                   COALESCE(SUM(amount) OVER w, 0.0) AS s_prior,
                   COALESCE(SUM(amount * amount) OVER w, 0.0) AS ss_prior
            FROM base
            WINDOW w AS (PARTITION BY {entity} ORDER BY ts_ms
                         ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
            """
        )

        for step, window in enumerate(self.registry.velocity_windows(), start=1):
            buckets = self.registry.buckets_for(window)
            previous, current = current, f"vel_{alias}_{step}"
            suffix = window
            self.connection.execute(
                f"""
                CREATE OR REPLACE TEMP TABLE {current} AS
                SELECT p.*,
                       p.n_prior - COALESCE(c.cn, 0) AS n_{suffix},
                       -- An empty window must be exactly zero: subtracting two
                       -- large running totals otherwise leaves float residue.
                       CASE WHEN p.n_prior - COALESCE(c.cn, 0) = 0 THEN 0.0
                            ELSE p.s_prior - COALESCE(c.cs, 0.0) END AS s_{suffix},
                       CASE WHEN p.n_prior - COALESCE(c.cn, 0) = 0 THEN 0.0
                            ELSE p.ss_prior - COALESCE(c.css, 0.0) END AS ss_{suffix}
                FROM {previous} p
                ASOF LEFT JOIN {cum_table} c
                  ON p.entity = c.entity AND c.bucket <= p.bucket - {buckets}
                """
            )
            self.connection.execute(f"DROP TABLE IF EXISTS {previous}")
        return current

    def _build_fanout(self) -> list[str]:
        """Exact sliding-window distinct counts, in O(n log n).

        Semantics: an event counts towards row *r* when it is the **last**
        occurrence of its value before ``r.ts`` and that occurrence is inside
        the window -- precisely what the online sorted set (member = value,
        score = last-seen timestamp) returns from a ZCOUNT.

        Implementation: each event "owns" the interval from its own timestamp
        until either the value recurs or the window expires, whichever comes
        first.  The distinct count at *t* is then

            (events of this entity before t) - (intervals already closed before t)

        which is two cumulative counts rather than the obvious self-join.  The
        self-join is quadratic inside an entity partition and dominated the
        whole feature build (175s of 200s on a 31-day slice).
        """
        tables: list[str] = []
        for index, (entity, counted, window) in enumerate(self.registry.fanout_pairs()):
            table = f"fanout_{index}"
            span = window_ms(window)
            self.connection.execute(
                f"""
                CREATE OR REPLACE TEMP TABLE {table} AS
                WITH events AS (
                    SELECT {entity} AS entity, ts_ms,
                           LEAD(ts_ms) OVER (PARTITION BY {entity}, {counted} ORDER BY ts_ms)
                               AS next_ts
                    FROM base
                ),
                spans AS (
                    SELECT entity,
                           LEAST(COALESCE(next_ts, ts_ms + {span}), ts_ms + {span}) AS end_ts
                    FROM events
                ),
                closed AS (
                    SELECT entity, end_ts,
                           COUNT(*) OVER (PARTITION BY entity ORDER BY end_ts
                                          ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
                               AS cum_closed
                    FROM spans
                ),
                closed_by_ts AS (
                    SELECT entity, end_ts, MAX(cum_closed) AS cum_closed
                    FROM closed GROUP BY 1, 2
                ),
                rows_with_prior AS (
                    SELECT txn_id, {entity} AS entity, ts_ms,
                           COALESCE(COUNT(*) OVER (PARTITION BY {entity} ORDER BY ts_ms
                               ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0) AS n_prior
                    FROM base
                )
                SELECT r.txn_id, r.n_prior - COALESCE(c.cum_closed, 0) AS value
                FROM rows_with_prior r
                ASOF LEFT JOIN closed_by_ts c
                  ON r.entity = c.entity AND c.end_ts <= r.ts_ms - 1
                """
            )
            tables.append(table)
        return tables

    def _build_recency(self) -> None:
        self.connection.execute(
            """
            CREATE OR REPLACE TEMP TABLE recency AS
            SELECT txn_id,
                   LAG(ts_ms) OVER wc AS prev_card_ts,
                   LAG(lat) OVER wc AS prev_lat,
                   LAG(lon) OVER wc AS prev_lon,
                   LAG(ts_ms) OVER wd AS prev_device_ts
            FROM base
            WINDOW wc AS (PARTITION BY card_id ORDER BY ts_ms),
                   wd AS (PARTITION BY device_id ORDER BY ts_ms)
            """
        )

    # ------------------------------------------------------------------
    def _final_select(self, velocity_tables: dict[str, str], fanout_tables: list[str]) -> str:
        registry = self.registry
        columns: list[str] = []

        def velocity_ref(entity: str, window: str, stat: str) -> str:
            return f"v_{ENTITY_ALIAS[entity]}.{stat}_{window}"

        def mean_expr(entity: str, window: str) -> str:
            count = velocity_ref(entity, window, "n")
            total = velocity_ref(entity, window, "s")
            return f"CASE WHEN {count} > 0 THEN {total} / {count} ELSE 0.0 END"

        def std_expr(entity: str, window: str) -> str:
            count = velocity_ref(entity, window, "n")
            total = velocity_ref(entity, window, "s")
            square = velocity_ref(entity, window, "ss")
            return (
                f"CASE WHEN {count} > 1 THEN "
                f"sqrt(greatest(0.0, {square} / {count} - pow({total} / {count}, 2))) "
                f"ELSE 0.0 END"
            )

        for spec in registry.specs:
            if spec.kind is FeatureKind.VELOCITY:
                assert spec.entity is not None and spec.window is not None
                if spec.agg == "count":
                    expression = f"CAST({velocity_ref(spec.entity, spec.window, 'n')} AS DOUBLE)"
                elif spec.agg == "amount_sum":
                    expression = velocity_ref(spec.entity, spec.window, "s")
                elif spec.agg == "amount_mean":
                    expression = mean_expr(spec.entity, spec.window)
                elif spec.agg == "amount_std":
                    expression = std_expr(spec.entity, spec.window)
                else:  # pragma: no cover
                    raise ValueError(f"unknown aggregation {spec.agg}")
                columns.append(f"{expression} AS {spec.name}")

            elif spec.kind is FeatureKind.DEVIATION:
                assert spec.entity is not None and spec.window is not None
                count = velocity_ref(spec.entity, spec.window, "n")
                if spec.agg == "zscore":
                    columns.append(
                        f"CASE WHEN {count} > 1 THEN "
                        f"(b.amount - ({mean_expr(spec.entity, spec.window)})) / "
                        f"greatest({std_expr(spec.entity, spec.window)}, {registry.std_floor}) "
                        f"ELSE 0.0 END AS {spec.name}"
                    )
                else:
                    columns.append(
                        f"CASE WHEN {count} > 0 THEN "
                        f"b.amount / greatest({mean_expr(spec.entity, spec.window)}, 1.0) "
                        f"ELSE 0.0 END AS {spec.name}"
                    )

            elif spec.kind is FeatureKind.FANOUT:
                assert (
                    spec.entity is not None and spec.counted is not None and spec.window is not None
                )
                index = registry.fanout_pairs().index((spec.entity, spec.counted, spec.window))
                columns.append(f"CAST(COALESCE(f{index}.value, 0) AS DOUBLE) AS {spec.name}")

            elif spec.kind is FeatureKind.RECENCY:
                previous = "r.prev_card_ts" if spec.entity == "card_id" else "r.prev_device_ts"
                columns.append(
                    f"CASE WHEN {previous} IS NULL THEN -1.0 "
                    f"ELSE (b.ts_ms - {previous}) / 1000.0 END AS {spec.name}"
                )

            elif spec.kind is FeatureKind.GEO:
                distance = _haversine_sql("r.prev_lat", "r.prev_lon", "b.lat", "b.lon")
                if spec.name.endswith("_km_since_last_txn"):
                    columns.append(
                        f"CASE WHEN r.prev_card_ts IS NULL THEN -1.0 ELSE {distance} END "
                        f"AS {spec.name}"
                    )
                else:
                    columns.append(
                        "CASE WHEN r.prev_card_ts IS NULL OR b.ts_ms <= r.prev_card_ts THEN -1.0 "
                        f"ELSE ({distance}) / ((b.ts_ms - r.prev_card_ts) / 3600000.0) END "
                        f"AS {spec.name}"
                    )

            elif spec.kind is FeatureKind.TIME:
                hour = "extract('hour' FROM b.event_ts)"
                dow = "(extract('isodow' FROM b.event_ts) - 1)"
                mapping = {
                    "hour_sin": f"sin(2.0 * pi() * {hour} / 24.0)",
                    "hour_cos": f"cos(2.0 * pi() * {hour} / 24.0)",
                    "dow_sin": f"sin(2.0 * pi() * {dow} / 7.0)",
                    "dow_cos": f"cos(2.0 * pi() * {dow} / 7.0)",
                    "is_night": f"CASE WHEN {hour} < 6 THEN 1.0 ELSE 0.0 END",
                }
                columns.append(f"{mapping[spec.name]} AS {spec.name}")

            elif spec.kind is FeatureKind.RAW:
                high_risk = ", ".join(f"'{code}'" for code in sorted(registry.high_risk_mcc))
                mapping = {
                    "amount": "b.amount",
                    "amount_log": "ln(1.0 + b.amount)",
                    "is_cross_border": (
                        "CASE WHEN b.billing_country <> b.shipping_country THEN 1.0 ELSE 0.0 END"
                    ),
                    "is_high_risk_mcc": (
                        f"CASE WHEN b.mcc IN ({high_risk}) THEN 1.0 ELSE 0.0 END"
                        if high_risk
                        else "0.0"
                    ),
                    "is_new_card": (
                        f"CASE WHEN {velocity_ref('card_id', '30d', 'n')} = 0 THEN 1.0 ELSE 0.0 END"
                    ),
                    "channel_is_ecom": "CASE WHEN b.channel = 'ecom' THEN 1.0 ELSE 0.0 END",
                    "entry_mode_is_keyed": (
                        "CASE WHEN b.entry_mode = 'ecom_keyed' THEN 1.0 ELSE 0.0 END"
                    ),
                }
                columns.append(f"{mapping[spec.name]} AS {spec.name}")

        passthrough = [
            "b.txn_id",
            "b.event_ts",
            "b.ts_ms",
            "b.card_id",
            "b.card_bin",
            "b.device_id",
            "b.ip",
            "b.email_id",
            "b.email_domain",
            "b.merchant_id",
            "b.mcc",
            "b.currency",
            "b.billing_country",
            "b.shipping_country",
            "b.channel",
            "b.entry_mode",
            "b.lat",
            "b.lon",
            "b.is_fraud",
            "b.fraud_type",
            "b.label_available_ts",
        ]

        joins = [
            f"LEFT JOIN {table} v_{ENTITY_ALIAS[entity]} ON v_{ENTITY_ALIAS[entity]}.txn_id = b.txn_id"
            for entity, table in velocity_tables.items()
        ]
        joins += [
            f"LEFT JOIN {table} f{index} ON f{index}.txn_id = b.txn_id"
            for index, table in enumerate(fanout_tables)
        ]
        joins.append("LEFT JOIN recency r ON r.txn_id = b.txn_id")

        return (
            "SELECT "
            + ", ".join(passthrough + columns)
            + " FROM base b "
            + " ".join(joins)
            + " ORDER BY b.ts_ms"
        )


# ----------------------------------------------------------------------
# graph block
# ----------------------------------------------------------------------
def materialise_graph_features(
    frame: pd.DataFrame,
    registry: FeatureRegistry | None = None,
    engine: str = "unionfind",
) -> pd.DataFrame:
    """Daily identity-graph snapshots, joined back onto each transaction.

    Day *D*'s transactions are scored with the snapshot built from
    ``[D - window, D)``, so nothing a transaction can see is contemporaneous
    with it.
    """
    registry = registry or get_registry()
    graph_config = registry.graph_config
    window_span = window_ms(str(graph_config["window"]))
    two_hop_cap = int(graph_config.get("two_hop_cap", 5000))
    hub_cap = int(graph_config.get("hub_degree_cap", 50))
    respect_lag = bool(graph_config.get("respect_label_lag", True))

    ordered = frame.sort_values("ts_ms", kind="stable")
    ts_ms = ordered["ts_ms"].to_numpy(dtype=np.int64)
    cards = ordered["card_id"].to_numpy(dtype=object)
    devices = ordered["device_id"].to_numpy(dtype=object)
    emails = ordered["email_id"].to_numpy(dtype=object)
    ips = ordered["ip"].to_numpy(dtype=object)
    is_fraud = (
        ordered["is_fraud"].fillna(0).to_numpy(dtype=np.int64)
        if "is_fraud" in ordered.columns
        else np.zeros(len(ordered), dtype=np.int64)
    )
    if respect_lag and "label_available_ts" in ordered.columns:
        label_ms = np.asarray(series_to_epoch_ms(ordered["label_available_ts"]), dtype=np.int64)
    else:
        label_ms = ts_ms

    day_of = ts_ms // DAY_MS
    unique_days = np.unique(day_of)
    window_days = window_span // DAY_MS

    # Edges are kept as a rolling multiset so each day only pays for the day
    # that enters and the day that leaves, not for the whole 30-day window.
    edge_counts: Counter[tuple[str, str]] = Counter()
    rolling: deque[tuple[int, list[tuple[str, str]]]] = deque()
    per_day_edges: dict[int, list[tuple[str, str]]] = {}

    def edges_for_day(day: int) -> list[tuple[str, str]]:
        if day not in per_day_edges:
            start = int(np.searchsorted(day_of, day, side="left"))
            stop = int(np.searchsorted(day_of, day, side="right"))
            per_day_edges[day] = list(
                transaction_edges(
                    cards[start:stop].tolist(),
                    devices[start:stop].tolist(),
                    emails[start:stop].tolist(),
                    ips[start:stop].tolist(),
                )
            )
        return per_day_edges[day]

    sizes = np.ones(len(ordered), dtype=np.float64)
    fraud_rates = np.zeros(len(ordered), dtype=np.float64)
    two_hops = np.zeros(len(ordered), dtype=np.float64)

    first_day = int(unique_days[0])
    for day in unique_days:
        day = int(day)
        day_start_ms = day * DAY_MS

        # Roll the window: add day-1, evict anything older than the window.
        if day - 1 >= first_day:
            new_edges = edges_for_day(day - 1)
            if new_edges:
                rolling.append((day - 1, new_edges))
                edge_counts.update(new_edges)
        while rolling and rolling[0][0] < day - window_days:
            _, expired = rolling.popleft()
            for edge in expired:
                if edge_counts[edge] <= 1:
                    del edge_counts[edge]
                else:
                    edge_counts[edge] -= 1

        low = int(np.searchsorted(ts_ms, day_start_ms - window_span, side="left"))
        high = int(np.searchsorted(ts_ms, day_start_ms, side="left"))
        day_start = high
        day_stop = int(np.searchsorted(day_of, day, side="right"))

        window_cards = cards[low:high]
        active_cards = pd.unique(cards[day_start:day_stop])

        if high <= low or not len(edge_counts):
            sizes[day_start:day_stop] = DEFAULT_STATS.component_size
            fraud_rates[day_start:day_stop] = DEFAULT_STATS.component_fraud_rate
            two_hops[day_start:day_stop] = DEFAULT_STATS.two_hop_count
            continue

        card_txn_counts = Counter(window_cards.tolist())
        landed = (is_fraud[low:high] == 1) & (label_ms[low:high] < day_start_ms)
        card_fraud_counts = Counter(window_cards[landed].tolist())

        stats = build_snapshot(
            edge_counts.keys(),
            card_txn_counts,
            card_fraud_counts,
            cards_of_interest=active_cards,
            two_hop_cap=two_hop_cap,
            hub_degree_cap=hub_cap,
            engine=engine,
        )
        default = DEFAULT_STATS
        lookup: dict[str, NodeStats] = stats
        day_cards = cards[day_start:day_stop]
        sizes[day_start:day_stop] = [lookup.get(card, default).component_size for card in day_cards]
        fraud_rates[day_start:day_stop] = [
            lookup.get(card, default).component_fraud_rate for card in day_cards
        ]
        two_hops[day_start:day_stop] = [
            lookup.get(card, default).two_hop_count for card in day_cards
        ]

    return pd.DataFrame(
        {
            "txn_id": ordered["txn_id"].to_numpy(),
            "graph_component_size": sizes,
            "graph_component_fraud_rate": fraud_rates,
            "graph_two_hop_count": two_hops,
        }
    )


def build_snapshot_for_day(
    frame: pd.DataFrame,
    day_start: pd.Timestamp,
    registry: FeatureRegistry | None = None,
    engine: str = "unionfind",
) -> dict[str, Any]:
    """Build a single snapshot (used by the online publisher and by tests)."""
    registry = registry or get_registry()
    graph_config = registry.graph_config
    span = window_ms(str(graph_config["window"]))
    day_start_ms = int(pd.Timestamp(day_start).timestamp() * 1000)

    ts_ms = np.asarray(series_to_epoch_ms(frame["event_ts"]), dtype=np.int64)
    window = frame[(ts_ms >= day_start_ms - span) & (ts_ms < day_start_ms)]
    if window.empty:
        return {}

    edges = transaction_edges(
        window["card_id"].tolist(),
        window["device_id"].tolist(),
        window["email_id"].tolist(),
        window["ip"].tolist(),
    )
    card_txn_counts = Counter(window["card_id"].tolist())
    landed_mask = (window["is_fraud"] == 1) & (
        pd.to_datetime(window["label_available_ts"], utc=True)
        < pd.Timestamp(day_start).tz_convert("UTC")
    )
    card_fraud_counts = Counter(window.loc[landed_mask, "card_id"].tolist())

    return dict(
        build_snapshot(
            edges,
            card_txn_counts,
            card_fraud_counts,
            two_hop_cap=int(graph_config.get("two_hop_cap", 5000)),
            hub_degree_cap=int(graph_config.get("hub_degree_cap", 50)),
            engine=engine,
        )
    )
