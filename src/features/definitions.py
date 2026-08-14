"""The single source of truth for every feature in the system.

Both materialisers read this registry:

    configs/features.yaml
            |
            v
      FeatureRegistry  ---> features/offline.py   (DuckDB SQL, vectorised)
                       ---> features/online.py    (Redis, one transaction)

Nothing else is allowed to invent a feature name.  ``tests/test_feature_parity.py``
replays a held-out day through both materialisers and fails the build if any
value diverges, which is what makes the two implementations safe to keep.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from enum import Enum
from typing import Any

from core.config import get_settings, load_yaml
from core.time_utils import window_ms, window_seconds

# Short names used in feature names, keyed by canonical column.
ENTITY_ALIAS: dict[str, str] = {
    "card_id": "card",
    "device_id": "device",
    "ip": "ip",
    "merchant_id": "merchant",
    "email_domain": "email",
}

AGG_ALIAS: dict[str, str] = {
    "count": "txn_count",
    "amount_sum": "amount_sum",
    "amount_mean": "amount_mean",
    "amount_std": "amount_std",
}

# Sentinel used when an entity has no prior event.  Shared by both paths so
# that "no history" is a value the model can learn from rather than a NaN.
NO_HISTORY = -1.0


class FeatureKind(str, Enum):
    VELOCITY = "velocity"
    DEVIATION = "deviation"
    FANOUT = "fanout"
    RECENCY = "recency"
    GEO = "geo"
    TIME = "time"
    TARGET_ENCODING = "target_encoding"
    GRAPH = "graph"
    RAW = "raw"


@dataclass(frozen=True)
class FeatureSpec:
    """One feature.  ``kind`` decides which materialiser branch computes it."""

    name: str
    kind: FeatureKind
    description: str
    entity: str | None = None
    window: str | None = None
    agg: str | None = None
    counted: str | None = None
    column: str | None = None

    @property
    def window_seconds(self) -> int:
        if self.window is None:
            raise ValueError(f"feature {self.name} has no window")
        return window_seconds(self.window)

    @property
    def window_ms(self) -> int:
        if self.window is None:
            raise ValueError(f"feature {self.name} has no window")
        return window_ms(self.window)


class FeatureRegistry:
    """Materialises ``configs/features.yaml`` into an ordered list of specs."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.version: str = str(config.get("version", "features_v0"))
        self.bucket_seconds: int = int(config["bucket_seconds"])
        self.high_risk_mcc: frozenset[str] = frozenset(config.get("high_risk_mcc", []))
        self.specs: tuple[FeatureSpec, ...] = tuple(self._build())
        self._by_name = {spec.name: spec for spec in self.specs}

    # -- construction -----------------------------------------------------
    def _build(self) -> list[FeatureSpec]:
        specs: list[FeatureSpec] = []
        specs.extend(self._velocity_specs())
        specs.extend(self._deviation_specs())
        specs.extend(self._fanout_specs())
        specs.extend(self._recency_specs())
        specs.extend(self._geo_specs())
        specs.extend(self._time_specs())
        specs.extend(self._target_encoding_specs())
        specs.extend(self._graph_specs())
        specs.extend(self._raw_specs())
        return specs

    def _velocity_specs(self) -> list[FeatureSpec]:
        section = self.config["velocity"]
        specs: list[FeatureSpec] = []
        for entity in section["entities"]:
            alias = ENTITY_ALIAS[entity]
            for window in section["windows"]:
                for agg in section["aggregations"]:
                    specs.append(
                        FeatureSpec(
                            name=f"{alias}_{AGG_ALIAS[agg]}_{window}",
                            kind=FeatureKind.VELOCITY,
                            entity=entity,
                            window=window,
                            agg=agg,
                            description=f"{agg} of transactions on this {alias} in the last {window}",
                        )
                    )
        return specs

    def _deviation_specs(self) -> list[FeatureSpec]:
        section = self.config["deviation"]
        zscore_window = str(section["zscore_window"])
        ratio_window = str(section["ratio_window"])
        return [
            FeatureSpec(
                name=f"card_amount_std_{zscore_window}",
                kind=FeatureKind.VELOCITY,
                entity="card_id",
                window=zscore_window,
                agg="amount_std",
                description=f"stddev of this card's amounts over {zscore_window}",
            ),
            FeatureSpec(
                name=f"card_amount_zscore_{zscore_window}",
                kind=FeatureKind.DEVIATION,
                entity="card_id",
                window=zscore_window,
                agg="zscore",
                description="current amount as a z-score against the card's own history",
            ),
            FeatureSpec(
                name=f"card_amount_ratio_mean_{ratio_window}",
                kind=FeatureKind.DEVIATION,
                entity="card_id",
                window=ratio_window,
                agg="ratio",
                description="current amount divided by the card's trailing mean",
            ),
        ]

    def _fanout_specs(self) -> list[FeatureSpec]:
        specs = []
        for entity, counted, window in self.config["fanout"]["pairs"]:
            specs.append(
                FeatureSpec(
                    name=f"{ENTITY_ALIAS[entity]}_distinct_{ENTITY_ALIAS[counted]}_{window}",
                    kind=FeatureKind.FANOUT,
                    entity=entity,
                    counted=counted,
                    window=window,
                    description=(
                        f"distinct {ENTITY_ALIAS[counted]} values seen on this "
                        f"{ENTITY_ALIAS[entity]} in the last {window}"
                    ),
                )
            )
        return specs

    def _recency_specs(self) -> list[FeatureSpec]:
        return [
            FeatureSpec(
                name=f"{ENTITY_ALIAS[entity]}_seconds_since_last_txn",
                kind=FeatureKind.RECENCY,
                entity=entity,
                description=f"seconds since the previous transaction on this {ENTITY_ALIAS[entity]}",
            )
            for entity in self.config["recency"]["entities"]
        ]

    def _geo_specs(self) -> list[FeatureSpec]:
        return [
            FeatureSpec(
                name="card_km_since_last_txn",
                kind=FeatureKind.GEO,
                entity="card_id",
                description="great-circle distance from the card's previous transaction",
            ),
            FeatureSpec(
                name="card_implied_kmh_since_last_txn",
                kind=FeatureKind.GEO,
                entity="card_id",
                description="implied travel speed since the previous transaction (impossible travel)",
            ),
        ]

    def _time_specs(self) -> list[FeatureSpec]:
        return [
            FeatureSpec(name="hour_sin", kind=FeatureKind.TIME, description="cyclical hour-of-day"),
            FeatureSpec(name="hour_cos", kind=FeatureKind.TIME, description="cyclical hour-of-day"),
            FeatureSpec(name="dow_sin", kind=FeatureKind.TIME, description="cyclical day-of-week"),
            FeatureSpec(name="dow_cos", kind=FeatureKind.TIME, description="cyclical day-of-week"),
            FeatureSpec(name="is_night", kind=FeatureKind.TIME, description="00:00-05:59 UTC flag"),
        ]

    def _target_encoding_specs(self) -> list[FeatureSpec]:
        return [
            FeatureSpec(
                name=f"te_{column}",
                kind=FeatureKind.TARGET_ENCODING,
                column=column,
                description=f"smoothed out-of-fold target encoding of {column}",
            )
            for column in self.config["target_encoding"]["columns"]
        ]

    def _graph_specs(self) -> list[FeatureSpec]:
        window = str(self.config["graph"]["window"])
        return [
            FeatureSpec(
                name="graph_component_size",
                kind=FeatureKind.GRAPH,
                window=window,
                description="nodes in this card's identity component (rolling 30d snapshot)",
            ),
            FeatureSpec(
                name="graph_component_fraud_rate",
                kind=FeatureKind.GRAPH,
                window=window,
                description="confirmed-fraud rate of the component, using only landed chargebacks",
            ),
            FeatureSpec(
                name="graph_two_hop_count",
                kind=FeatureKind.GRAPH,
                window=window,
                description="cards reachable from this card within two hops",
            ),
        ]

    def _raw_specs(self) -> list[FeatureSpec]:
        return [
            FeatureSpec(
                name="amount",
                kind=FeatureKind.RAW,
                column="amount",
                description="transaction amount",
            ),
            FeatureSpec(
                name="amount_log",
                kind=FeatureKind.RAW,
                column="amount",
                description="log1p(amount)",
            ),
            FeatureSpec(
                name="is_cross_border",
                kind=FeatureKind.RAW,
                description="billing country differs from shipping country",
            ),
            FeatureSpec(
                name="is_high_risk_mcc",
                kind=FeatureKind.RAW,
                description="MCC is on the high-risk list",
            ),
            FeatureSpec(
                name="is_new_card",
                kind=FeatureKind.RAW,
                description="no prior transaction on this card in 30d",
            ),
            FeatureSpec(
                name="channel_is_ecom", kind=FeatureKind.RAW, description="card-not-present"
            ),
            FeatureSpec(
                name="entry_mode_is_keyed",
                kind=FeatureKind.RAW,
                description="PAN keyed rather than chip/token",
            ),
        ]

    # -- lookups ----------------------------------------------------------
    @property
    def names(self) -> list[str]:
        return [spec.name for spec in self.specs]

    def by_kind(self, kind: FeatureKind) -> list[FeatureSpec]:
        return [spec for spec in self.specs if spec.kind is kind]

    def get(self, name: str) -> FeatureSpec:
        return self._by_name[name]

    def velocity_entities(self) -> list[str]:
        return list(self.config["velocity"]["entities"])

    def velocity_windows(self) -> list[str]:
        return list(self.config["velocity"]["windows"])

    def deviation_windows(self) -> tuple[str, str]:
        section = self.config["deviation"]
        return str(section["zscore_window"]), str(section["ratio_window"])

    @property
    def std_floor(self) -> float:
        return float(self.config["deviation"]["std_floor"])

    def fanout_pairs(self) -> list[tuple[str, str, str]]:
        return [
            (entity, counted, window) for entity, counted, window in self.config["fanout"]["pairs"]
        ]

    def buckets_for(self, window: str) -> int:
        seconds = window_seconds(window)
        if seconds % self.bucket_seconds != 0:
            raise ValueError(
                f"window {window} is not a multiple of bucket_seconds={self.bucket_seconds}"
            )
        return seconds // self.bucket_seconds

    @property
    def graph_config(self) -> dict[str, Any]:
        return dict(self.config["graph"])

    @property
    def target_encoding_config(self) -> dict[str, Any]:
        return dict(self.config["target_encoding"])


@functools.lru_cache(maxsize=4)
def get_registry(path: str | None = None) -> FeatureRegistry:
    settings = get_settings()
    return FeatureRegistry(load_yaml(path or settings.features_config))


def feature_names(path: str | None = None) -> list[str]:
    return get_registry(path).names
