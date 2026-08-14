"""Online feature materialiser: the same definitions, served from Redis.

Read path (hot, one transaction):

    ~32 commands in a single pipeline == one round trip
      * 1 HMGET per entity      -> running totals before this event
      * 1 ZREVRANGEBYSCORE per (entity, window) -> cumulative total at the
        window's left edge; O(1) regardless of how long the window is
      * 1 ZCOUNT per fan-out pair  -> exact sliding-window distinct count
      * 2 HMGET  -> last-seen timestamp/geo for recency and impossible travel
      * 3 HGET   -> published identity-graph snapshot
      * 4 HGET   -> published target-encoding table

Write path (after the decision is returned): atomic HINCRBY/HINCRBYFLOAT so
concurrent writers on the same entity stay correct, then the bucket checkpoint
is rewritten from the returned totals.

The arithmetic must match ``features/offline.py`` exactly; that is what
``tests/test_feature_parity.py`` proves.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from core.logging_setup import get_logger
from core.schema import Transaction
from core.time_utils import to_ms, window_ms
from features.definitions import ENTITY_ALIAS, FeatureKind, FeatureRegistry, get_registry
from features.graph import NodeStats
from features.target_encoding import TargetEncodingTable

LOG = get_logger(__name__)

EARTH_RADIUS_KM = 6371.0088
KEY_TTL_SECONDS = 32 * 86_400
NEG_INF = "-inf"
POS_INF = "+inf"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Must stay identical to ``_haversine_sql`` in features/offline.py."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    inner = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(max(0.0, inner)))


@dataclass
class EntityState:
    """Running totals plus the per-window left-edge checkpoints."""

    n_prior: int = 0
    s_prior: float = 0.0
    ss_prior: float = 0.0
    left: dict[str, tuple[int, float, float]] = field(default_factory=dict)

    def window(self, window: str) -> tuple[int, float, float]:
        left_n, left_s, left_ss = self.left.get(window, (0, 0.0, 0.0))
        count = self.n_prior - left_n
        if count <= 0:
            return 0, 0.0, 0.0
        return count, self.s_prior - left_s, self.ss_prior - left_ss


def _parse_checkpoint(raw: Any) -> tuple[int, float, float]:
    if not raw:
        return 0, 0.0, 0.0
    member = raw[0] if isinstance(raw, list | tuple) else raw
    if isinstance(member, bytes):  # pragma: no cover - decode_responses=True
        member = member.decode()
    _, count, total, square = str(member).split("|")
    return int(count), float(total), float(square)


class OnlineFeatureStore:
    """Redis-backed materialiser for a single transaction."""

    def __init__(
        self,
        client: Any,
        registry: FeatureRegistry | None = None,
        target_encoding: TargetEncodingTable | None = None,
    ) -> None:
        self.client = client
        self.registry = registry or get_registry()
        self.target_encoding = target_encoding
        self.bucket_ms = self.registry.bucket_seconds * 1000

    # -- key layout -------------------------------------------------------
    @staticmethod
    def agg_key(alias: str, entity_id: str) -> str:
        return f"agg:{alias}:{entity_id}"

    @staticmethod
    def checkpoint_key(alias: str, entity_id: str) -> str:
        return f"cum:{alias}:{entity_id}"

    @staticmethod
    def distinct_key(alias: str, counted: str, entity_id: str) -> str:
        return f"dst:{alias}:{counted}:{entity_id}"

    @staticmethod
    def last_key(alias: str, entity_id: str) -> str:
        return f"last:{alias}:{entity_id}"

    GRAPH_SIZE_KEY = "gsnap:component_size"
    GRAPH_RATE_KEY = "gsnap:component_fraud_rate"
    GRAPH_HOP_KEY = "gsnap:two_hop_count"
    GRAPH_META_KEY = "gsnap:meta"

    @staticmethod
    def te_key(column: str) -> str:
        return f"te:{column}"

    # -- read path --------------------------------------------------------
    def compute(self, txn: Transaction) -> dict[str, float]:
        registry = self.registry
        ts_ms = to_ms(txn.event_ts)
        bucket = ts_ms // self.bucket_ms

        entities = registry.velocity_entities()
        windows = registry.velocity_windows()
        fanout_pairs = registry.fanout_pairs()

        pipeline = self.client.pipeline(transaction=False)
        for entity in entities:
            alias = ENTITY_ALIAS[entity]
            entity_id = txn.entity(entity)
            pipeline.hmget(self.agg_key(alias, entity_id), "n", "s", "ss")
            for window in windows:
                left_bucket = bucket - registry.buckets_for(window)
                pipeline.zrevrangebyscore(
                    self.checkpoint_key(alias, entity_id),
                    left_bucket,
                    NEG_INF,
                    start=0,
                    num=1,
                )
        for entity, counted, window in fanout_pairs:
            pipeline.zcount(
                self.distinct_key(ENTITY_ALIAS[entity], ENTITY_ALIAS[counted], txn.entity(entity)),
                ts_ms - window_ms(window),
                POS_INF,
            )
        pipeline.hmget(self.last_key("card", txn.card_id), "ts_ms", "lat", "lon")
        pipeline.hmget(self.last_key("device", txn.device_id), "ts_ms", "lat", "lon")
        pipeline.hget(self.GRAPH_SIZE_KEY, txn.card_id)
        pipeline.hget(self.GRAPH_RATE_KEY, txn.card_id)
        pipeline.hget(self.GRAPH_HOP_KEY, txn.card_id)
        te_columns = list(registry.target_encoding_config["columns"])
        for column in te_columns:
            pipeline.hget(self.te_key(column), str(getattr(txn, column)))
        results = pipeline.execute()

        cursor = 0
        states: dict[str, EntityState] = {}
        for entity in entities:
            totals = results[cursor]
            cursor += 1
            state = EntityState(
                n_prior=int(totals[0] or 0),
                s_prior=float(totals[1] or 0.0),
                ss_prior=float(totals[2] or 0.0),
            )
            for window in windows:
                state.left[window] = _parse_checkpoint(results[cursor])
                cursor += 1
            states[entity] = state

        fanout_values: dict[tuple[str, str, str], int] = {}
        for entity, counted, window in fanout_pairs:
            fanout_values[(entity, counted, window)] = int(results[cursor] or 0)
            cursor += 1

        last_card = results[cursor]
        cursor += 1
        last_device = results[cursor]
        cursor += 1
        graph_size = results[cursor]
        cursor += 1
        graph_rate = results[cursor]
        cursor += 1
        graph_hop = results[cursor]
        cursor += 1
        te_values = {column: results[cursor + offset] for offset, column in enumerate(te_columns)}

        return self._assemble(
            txn,
            ts_ms,
            states,
            fanout_values,
            last_card,
            last_device,
            (graph_size, graph_rate, graph_hop),
            te_values,
        )

    def _assemble(
        self,
        txn: Transaction,
        ts_ms: int,
        states: Mapping[str, EntityState],
        fanout_values: Mapping[tuple[str, str, str], int],
        last_card: list[Any],
        last_device: list[Any],
        graph: tuple[Any, Any, Any],
        te_values: Mapping[str, Any],
    ) -> dict[str, float]:
        registry = self.registry
        features: dict[str, float] = {}
        amount = float(txn.amount)

        def window_stats(entity: str, window: str) -> tuple[int, float, float, float]:
            count, total, square = states[entity].window(window)
            mean = total / count if count > 0 else 0.0
            std = math.sqrt(max(0.0, square / count - mean * mean)) if count > 1 else 0.0
            return count, total, mean, std

        for spec in registry.specs:
            if spec.kind is FeatureKind.VELOCITY:
                assert spec.entity is not None and spec.window is not None
                count, total, mean, std = window_stats(spec.entity, spec.window)
                if spec.agg == "count":
                    features[spec.name] = float(count)
                elif spec.agg == "amount_sum":
                    features[spec.name] = total
                elif spec.agg == "amount_mean":
                    features[spec.name] = mean
                else:
                    features[spec.name] = std

            elif spec.kind is FeatureKind.DEVIATION:
                assert spec.entity is not None and spec.window is not None
                count, _, mean, std = window_stats(spec.entity, spec.window)
                if spec.agg == "zscore":
                    features[spec.name] = (
                        (amount - mean) / max(std, registry.std_floor) if count > 1 else 0.0
                    )
                else:
                    features[spec.name] = amount / max(mean, 1.0) if count > 0 else 0.0

            elif spec.kind is FeatureKind.FANOUT:
                assert (
                    spec.entity is not None and spec.counted is not None and spec.window is not None
                )
                features[spec.name] = float(fanout_values[(spec.entity, spec.counted, spec.window)])

            elif spec.kind is FeatureKind.RECENCY:
                source = last_card if spec.entity == "card_id" else last_device
                previous = source[0] if source else None
                features[spec.name] = (
                    (ts_ms - int(previous)) / 1000.0 if previous is not None else -1.0
                )

            elif spec.kind is FeatureKind.GEO:
                previous_ts = last_card[0] if last_card else None
                if previous_ts is None:
                    features[spec.name] = -1.0
                    continue
                distance = haversine_km(float(last_card[1]), float(last_card[2]), txn.lat, txn.lon)
                if spec.name.endswith("_km_since_last_txn"):
                    features[spec.name] = distance
                else:
                    elapsed_ms = ts_ms - int(previous_ts)
                    features[spec.name] = (
                        distance / (elapsed_ms / 3_600_000.0) if elapsed_ms > 0 else -1.0
                    )

            elif spec.kind is FeatureKind.TIME:
                hour = txn.event_ts.hour
                dow = txn.event_ts.weekday()  # Monday=0, matches isodow-1 offline
                features["hour_sin"] = math.sin(2.0 * math.pi * hour / 24.0)
                features["hour_cos"] = math.cos(2.0 * math.pi * hour / 24.0)
                features["dow_sin"] = math.sin(2.0 * math.pi * dow / 7.0)
                features["dow_cos"] = math.cos(2.0 * math.pi * dow / 7.0)
                features["is_night"] = 1.0 if hour < 6 else 0.0

            elif spec.kind is FeatureKind.TARGET_ENCODING:
                assert spec.column is not None
                raw = te_values.get(spec.column)
                if raw is not None:
                    features[spec.name] = float(raw)
                elif self.target_encoding is not None:
                    features[spec.name] = self.target_encoding.prior
                else:
                    features[spec.name] = 0.0

            elif spec.kind is FeatureKind.GRAPH:
                size, rate, hop = graph
                mapping = {
                    "graph_component_size": float(size) if size is not None else 1.0,
                    "graph_component_fraud_rate": float(rate) if rate is not None else 0.0,
                    "graph_two_hop_count": float(hop) if hop is not None else 0.0,
                }
                features[spec.name] = mapping[spec.name]

            elif spec.kind is FeatureKind.RAW:
                mapping = {
                    "amount": amount,
                    "amount_log": math.log1p(amount),
                    "is_cross_border": 1.0 if txn.billing_country != txn.shipping_country else 0.0,
                    "is_high_risk_mcc": 1.0 if txn.mcc in registry.high_risk_mcc else 0.0,
                    "is_new_card": 1.0 if states["card_id"].window("30d")[0] == 0 else 0.0,
                    "channel_is_ecom": 1.0 if txn.channel.value == "ecom" else 0.0,
                    "entry_mode_is_keyed": 1.0 if txn.entry_mode.value == "ecom_keyed" else 0.0,
                }
                features[spec.name] = mapping[spec.name]

        return features

    # -- write path -------------------------------------------------------
    def update(self, txn: Transaction) -> None:
        """Fold one transaction into the online state (after the decision)."""
        registry = self.registry
        ts_ms = to_ms(txn.event_ts)
        bucket = ts_ms // self.bucket_ms
        amount = float(txn.amount)

        pipeline = self.client.pipeline(transaction=False)
        entities = registry.velocity_entities()
        for entity in entities:
            alias = ENTITY_ALIAS[entity]
            key = self.agg_key(alias, txn.entity(entity))
            pipeline.hincrby(key, "n", 1)
            pipeline.hincrbyfloat(key, "s", amount)
            pipeline.hincrbyfloat(key, "ss", amount * amount)
            pipeline.expire(key, KEY_TTL_SECONDS)
        totals = pipeline.execute()

        pipeline = self.client.pipeline(transaction=False)
        for index, entity in enumerate(entities):
            alias = ENTITY_ALIAS[entity]
            entity_id = txn.entity(entity)
            count = int(totals[index * 4])
            total = float(totals[index * 4 + 1])
            square = float(totals[index * 4 + 2])
            checkpoint = self.checkpoint_key(alias, entity_id)
            # One checkpoint per bucket: replace the bucket's previous value.
            pipeline.zremrangebyscore(checkpoint, bucket, bucket)
            pipeline.zadd(checkpoint, {f"{bucket}|{count}|{total!r}|{square!r}": bucket})
            # No score-based trimming here: the checkpoint immediately below a
            # window's left edge is still needed however old it is (a dormant
            # entity's last checkpoint answers every later read).  Memory is
            # bounded instead by the key TTL -- at most one member per active
            # bucket inside the retention window.
            pipeline.expire(checkpoint, KEY_TTL_SECONDS)

        for entity, counted, _window in registry.fanout_pairs():
            key = self.distinct_key(ENTITY_ALIAS[entity], ENTITY_ALIAS[counted], txn.entity(entity))
            # Score = last-seen timestamp, so ZCOUNT over [t-W, +inf) is an
            # exact sliding-window distinct count.
            pipeline.zadd(key, {txn.entity(counted): ts_ms})
            pipeline.expire(key, KEY_TTL_SECONDS)

        for alias, entity_id in (("card", txn.card_id), ("device", txn.device_id)):
            key = self.last_key(alias, entity_id)
            pipeline.hset(key, mapping={"ts_ms": ts_ms, "lat": txn.lat, "lon": txn.lon})
            pipeline.expire(key, KEY_TTL_SECONDS)
        pipeline.execute()

    # -- published artefacts ----------------------------------------------
    def publish_graph_snapshot(
        self, stats: Mapping[str, NodeStats], snapshot_day: str, chunk_size: int = 5000
    ) -> int:
        """Publish a daily identity-graph snapshot for the serving path."""
        items = list(stats.items())
        for start in range(0, len(items), chunk_size):
            chunk = items[start : start + chunk_size]
            pipeline = self.client.pipeline(transaction=False)
            pipeline.hset(
                self.GRAPH_SIZE_KEY,
                mapping={card: value.component_size for card, value in chunk},
            )
            pipeline.hset(
                self.GRAPH_RATE_KEY,
                mapping={card: repr(value.component_fraud_rate) for card, value in chunk},
            )
            pipeline.hset(
                self.GRAPH_HOP_KEY,
                mapping={card: value.two_hop_count for card, value in chunk},
            )
            pipeline.execute()
        self.client.hset(
            self.GRAPH_META_KEY, mapping={"snapshot_day": snapshot_day, "cards": len(items)}
        )
        LOG.info("graph_snapshot_published", day=snapshot_day, cards=len(items))
        return len(items)

    def publish_target_encoding(self, table: TargetEncodingTable) -> None:
        self.target_encoding = table
        for column, mapping in table.columns.items():
            if not mapping:
                continue
            key = self.te_key(column)
            self.client.delete(key)
            items = list(mapping.items())
            for start in range(0, len(items), 5000):
                chunk = dict(items[start : start + 5000])
                self.client.hset(key, mapping={k: repr(v) for k, v in chunk.items()})
        self.client.hset(
            "te:meta", mapping={"prior": repr(table.prior), "smoothing": repr(table.smoothing)}
        )
        LOG.info("target_encoding_published", columns=list(table.columns))

    def prime(self, transactions: Iterable[Transaction]) -> int:
        """Replay history into Redis (used by the demo and the parity test)."""
        count = 0
        for txn in transactions:
            self.update(txn)
            count += 1
        return count
