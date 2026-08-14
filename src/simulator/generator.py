"""Synthetic transaction generator.

Produces both:
  * a historical parquet dataset used for training / backtesting, and
  * a live stream used by the demo,
from the *same* population and the *same* typology code, so what the model was
trained on and what the demo shows are the same process.
"""

from __future__ import annotations

import heapq
import itertools
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from core.config import load_yaml
from core.logging_setup import get_logger
from core.schema import TRANSACTION_COLUMNS, Transaction
from simulator.profiles import CITIES, FOREIGN_CITIES, Population, build_population
from simulator.typologies import EPISODE_BUILDERS, MEAN_EPISODE_SIZE

LOG = get_logger(__name__)

DAY_MS = 86_400_000
HOUR_MS = 3_600_000

POS_MCCS = frozenset({"5411", "5812", "5541", "5311", "7011"})


@dataclass
class SimulatorConfig:
    """Parsed ``configs/simulator.yaml``."""

    raw: dict[str, Any]
    seed: int = 0

    @classmethod
    def load(cls, path: str = "configs/simulator.yaml") -> SimulatorConfig:
        raw = load_yaml(path)
        return cls(raw=raw, seed=int(raw.get("seed", 0)))

    def section(self, name: str) -> dict[str, Any]:
        value = self.raw.get(name, {})
        if not isinstance(value, dict):  # pragma: no cover
            raise TypeError(f"simulator config section {name!r} must be a mapping")
        return value

    @property
    def start(self) -> datetime:
        raw_start = str(self.section("timeline")["start"])
        return datetime.fromisoformat(raw_start.replace("Z", "+00:00")).astimezone(UTC)

    @property
    def days(self) -> int:
        return int(self.section("timeline")["days"])


@dataclass
class TransactionSimulator:
    """Deterministic given ``config.seed``."""

    config: SimulatorConfig
    population: Population = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.config.seed)
        pop_config = self.config.section("population")
        amounts = self.config.section("amounts")
        self.population = build_population(
            rng,
            n_cards=int(pop_config["cards"]),
            n_merchants=int(pop_config["merchants"]),
            ips_per_card_mean=float(pop_config["ips_per_card_mean"]),
            premium_card_share=float(pop_config["premium_card_share"]),
            card_median_mu=float(amounts["card_median_mu"]),
            card_median_sigma=float(amounts["card_median_sigma"]),
            premium_median_mu=float(amounts["premium_median_mu"]),
            shared_device_rate=float(pop_config.get("shared_device_rate", 0.10)),
            shared_email_rate=float(pop_config.get("shared_email_rate", 0.06)),
            nat_ip_rate=float(pop_config.get("nat_ip_rate", 0.03)),
        )

    # ------------------------------------------------------------------
    # historical dataset
    # ------------------------------------------------------------------
    def generate_history(
        self,
        days: int | None = None,
        drift_after_day: int | None = None,
    ) -> pd.DataFrame:
        """Generate the full historical table, sorted by event time."""
        rng = np.random.default_rng(self.config.seed + 1)
        days = days if days is not None else self.config.days
        start_ms = int(self.config.start.timestamp() * 1000)
        end_ms = start_ms + days * DAY_MS

        legit = self._generate_legit(rng, start_ms, days)
        legit = self._inject_legit_bursts(rng, legit, end_ms)
        fraud = self._generate_fraud(rng, start_ms, end_ms, len(legit), drift_after_day)

        frame = pd.concat([legit, fraud], ignore_index=True) if len(fraud) else legit
        frame = self._finalise(frame, rng, end_ms)
        LOG.info(
            "history_generated",
            rows=len(frame),
            fraud_rows=int(frame["is_fraud"].sum()),
            fraud_rate=round(float(frame["is_fraud"].mean()), 5),
            days=days,
        )
        return frame

    def _generate_legit(self, rng: np.random.Generator, start_ms: int, days: int) -> pd.DataFrame:
        volume = self.config.section("volume")
        amounts_config = self.config.section("amounts")
        population = self.population
        n_rows = int(volume["transactions_per_day"]) * days

        # Day selection with a weekend bump.
        day_index = np.arange(days)
        weekday = np.array(
            [(self.config.start.weekday() + int(offset)) % 7 for offset in day_index]
        )
        day_weights = np.where(weekday >= 5, float(volume["weekend_multiplier"]), 1.0)
        day_choice = rng.choice(days, size=n_rows, p=day_weights / day_weights.sum())

        # Diurnal curve.
        hours = np.arange(24)
        amplitude = float(volume["diurnal_amplitude"])
        peak = float(volume["diurnal_peak_hour"])
        hour_weights = 1.0 + amplitude * np.cos(2.0 * np.pi * (hours - peak) / 24.0)
        hour_weights = np.clip(hour_weights, 0.05, None)
        hour_choice = rng.choice(24, size=n_rows, p=hour_weights / hour_weights.sum())

        ts_ms = (
            start_ms
            + day_choice.astype(np.int64) * DAY_MS
            + hour_choice.astype(np.int64) * HOUR_MS
            + rng.integers(0, HOUR_MS, n_rows)
        )

        activity = population.card_activity
        card_index = rng.choice(population.n_cards, size=n_rows, p=activity / activity.sum())

        # 72% of spend goes to the card's own preferred merchants.
        use_preferred = rng.random(n_rows) < 0.72
        preferred_slot = rng.integers(0, population.card_preferred_merchants.shape[1], n_rows)
        preferred_merchant = population.card_preferred_merchants[card_index, preferred_slot]
        global_merchant = rng.choice(
            population.n_merchants,
            size=n_rows,
            p=population.merchant_popularity / population.merchant_popularity.sum(),
        )
        merchant_index = np.where(use_preferred, preferred_merchant, global_merchant)

        median = population.card_median_amount[card_index]
        amount = np.exp(
            np.log(median) + rng.normal(0.0, float(amounts_config["txn_sigma"]), n_rows)
        )
        amount = np.clip(amount, 10.0, float(amounts_config["max_amount"]))

        device = np.where(
            rng.random(n_rows) < 0.88,
            population.card_primary_device[card_index],
            population.card_secondary_device[card_index],
        )
        ip_slot = rng.integers(0, population.card_ips.shape[1], n_rows)
        ip = population.card_ips[card_index, ip_slot]

        mcc = population.merchant_mcc[merchant_index]
        pos_eligible = np.array([code in POS_MCCS for code in mcc])
        is_pos = pos_eligible & (rng.random(n_rows) < 0.62)
        channel = np.where(is_pos, "pos", "ecom")
        entry_mode = np.where(
            is_pos,
            np.where(rng.random(n_rows) < 0.8, "chip", "swipe"),
            np.where(rng.random(n_rows) < 0.35, "token", "ecom_keyed"),
        )

        lat = np.where(
            is_pos,
            population.merchant_lat[merchant_index],
            population.card_lat[card_index] + rng.normal(0.0, 0.02, n_rows),
        )
        lon = np.where(
            is_pos,
            population.merchant_lon[merchant_index],
            population.card_lon[card_index] + rng.normal(0.0, 0.02, n_rows),
        )

        foreign_shipping = rng.random(n_rows) < 0.015
        foreign_codes = np.array([entry[1] for entry in FOREIGN_CITIES], dtype=object)
        shipping_country = np.where(
            foreign_shipping,
            foreign_codes[rng.integers(0, len(foreign_codes), n_rows)],
            "IN",
        )

        return pd.DataFrame(
            {
                "txn_id": [f"t_{index:09d}" for index in range(n_rows)],
                "event_ts_ms": ts_ms.astype(np.int64),
                "card_id": population.card_ids[card_index],
                "card_bin": population.card_bins[card_index],
                "device_id": device,
                "ip": ip,
                "email_id": population.card_email_id[card_index],
                "email_domain": population.card_email[card_index],
                "merchant_id": population.merchant_ids[merchant_index],
                "mcc": mcc,
                "amount": np.round(amount, 2),
                "currency": "INR",
                "billing_country": "IN",
                "shipping_country": shipping_country,
                "channel": channel,
                "entry_mode": entry_mode,
                "lat": lat,
                "lon": lon,
                "is_fraud": np.zeros(n_rows, dtype=np.int64),
                "fraud_type": pd.Series([None] * n_rows, dtype=object),
            }
        )

    def _inject_legit_bursts(
        self, rng: np.random.Generator, legit: pd.DataFrame, end_ms: int
    ) -> pd.DataFrame:
        """Legitimate rapid-fire sessions and legitimate travel.

        Without these, card-testing bursts are the only source of high 1h
        velocity and takeovers are the only source of geographic jumps, so the
        model separates fraud perfectly and the metrics become fiction.  Real
        portfolios are full of multi-item checkouts, payment retries,
        subscription batches and cardholders who get on a plane.
        """
        volume = self.config.section("volume")
        burst_share = float(volume.get("legit_burst_share", 0.06))
        travel_share = float(volume.get("legit_travel_share", 0.02))
        population = self.population

        n_seeds = int(len(legit) * burst_share)
        extras: list[pd.DataFrame] = []
        if n_seeds > 0:
            seeds = legit.iloc[rng.choice(len(legit), size=n_seeds, replace=False)]
            repeats = rng.integers(2, 9, n_seeds)
            expanded = seeds.loc[seeds.index.repeat(repeats)].copy()
            count = len(expanded)
            # Same card, minutes apart, similar basket: a checkout session.
            expanded["event_ts_ms"] = expanded["event_ts_ms"].to_numpy() + rng.integers(
                5_000, 45 * 60_000, count
            )
            # Drop sessions that run past the end of the timeline.  Clipping
            # them instead piles hundreds of rows onto one millisecond, and the
            # uniquifier below then spreads that pile into the following day --
            # which silently produced a near-empty final day.
            expanded = expanded[expanded["event_ts_ms"] < end_ms]
            count = len(expanded)
            expanded["amount"] = np.round(
                np.clip(expanded["amount"].to_numpy() * rng.uniform(0.25, 2.0, count), 10.0, None),
                2,
            )
            expanded["txn_id"] = [f"b_{index:09d}" for index in range(count)]
            merchant_index = rng.choice(
                population.n_merchants,
                size=count,
                p=population.merchant_popularity / population.merchant_popularity.sum(),
            )
            switch = rng.random(count) < 0.45  # some sessions span merchants
            expanded.loc[switch, "merchant_id"] = population.merchant_ids[merchant_index][switch]
            expanded.loc[switch, "mcc"] = population.merchant_mcc[merchant_index][switch]
            extras.append(expanded)

        legit = pd.concat([legit, *extras], ignore_index=True) if extras else legit

        # Legitimate travel: a genuine cardholder transacting far from home
        # produces exactly the geo-velocity spike the takeover typology does.
        #
        # Travel is assigned per (card, day), not per transaction.  Picking rows
        # independently would teleport a cardholder between cities inside an
        # hour, which no real traveller does -- and it would make the
        # impossible-travel rule fire on several percent of good traffic.  Here
        # only the *first* authorisation after arrival looks fast, which is the
        # genuine false positive such a rule has to live with.
        day = legit["event_ts_ms"].to_numpy() // DAY_MS
        trips = pd.DataFrame({"card_id": legit["card_id"].to_numpy(), "day": day})
        unique_trips = trips.drop_duplicates()
        chosen = unique_trips.sample(frac=travel_share, random_state=int(rng.integers(0, 2**31)))
        chosen = chosen.assign(
            trip_domestic=rng.random(len(chosen)) < 0.7,
            trip_city=rng.integers(0, len(CITIES), len(chosen)),
            trip_foreign=rng.integers(0, len(FOREIGN_CITIES), len(chosen)),
        )
        merged = trips.merge(chosen, on=["card_id", "day"], how="left")
        travelling = merged["trip_city"].notna().to_numpy()
        n_travel = int(travelling.sum())
        if n_travel:
            domestic = merged.loc[travelling, "trip_domestic"].to_numpy().astype(bool)
            city_index = merged.loc[travelling, "trip_city"].to_numpy().astype(int)
            foreign_index = merged.loc[travelling, "trip_foreign"].to_numpy().astype(int)
            latitudes = np.where(
                domestic,
                np.array([CITIES[i][1] for i in city_index]),
                np.array([FOREIGN_CITIES[i][2] for i in foreign_index]),
            )
            longitudes = np.where(
                domestic,
                np.array([CITIES[i][2] for i in city_index]),
                np.array([FOREIGN_CITIES[i][3] for i in foreign_index]),
            )
            legit.loc[travelling, "lat"] = latitudes + rng.normal(0.0, 0.03, n_travel)
            legit.loc[travelling, "lon"] = longitudes + rng.normal(0.0, 0.03, n_travel)
            legit.loc[travelling, "shipping_country"] = np.where(
                domestic, "IN", np.array([FOREIGN_CITIES[i][1] for i in foreign_index])
            )
        return legit

    def _inject_friendly_fraud(self, rng: np.random.Generator, frame: pd.DataFrame) -> pd.DataFrame:
        """Chargeback abuse by the genuine cardholder.

        It carries a fraud label but leaves no transactional signature, so it
        is irreducible error.  Roughly a fifth of card disputes are of this
        kind; leaving it out is the single biggest reason synthetic fraud
        datasets produce implausible PR-AUC.
        """
        rate = float(self.config.section("labels").get("friendly_fraud_rate", 0.0))
        if rate <= 0:
            return frame
        legit_mask = frame["is_fraud"].to_numpy() == 0
        # Higher-value purchases are disputed more often, but not exclusively.
        weights = np.where(legit_mask, np.log1p(frame["amount"].to_numpy()), 0.0)
        if weights.sum() <= 0:  # pragma: no cover
            return frame
        n_disputes = int(rate * len(frame))
        chosen = rng.choice(
            len(frame),
            size=min(n_disputes, int(legit_mask.sum())),
            replace=False,
            p=weights / weights.sum(),
        )
        frame.loc[frame.index[chosen], "is_fraud"] = 1
        frame.loc[frame.index[chosen], "fraud_type"] = "friendly_fraud"
        return frame

    def _generate_fraud(
        self,
        rng: np.random.Generator,
        start_ms: int,
        end_ms: int,
        n_legit: int,
        drift_after_day: int | None,
    ) -> pd.DataFrame:
        fraud_config = self.config.section("fraud")
        typology_config = self.config.section("typologies")
        target_rate = float(fraud_config["target_rate"])
        target_fraud_rows = round(n_legit * target_rate / max(1e-9, 1.0 - target_rate))

        drift_ms = start_ms + drift_after_day * DAY_MS if drift_after_day is not None else None
        segments: list[tuple[int, int, dict[str, float]]] = []
        if drift_ms is None:
            segments.append((start_ms, end_ms, dict(fraud_config["mix"])))
        else:
            segments.append((start_ms, drift_ms, dict(fraud_config["mix"])))
            segments.append((drift_ms, end_ms, dict(fraud_config["drift_mix"])))

        rows: list[dict[str, Any]] = []
        counter = itertools.count()
        total_span = end_ms - start_ms
        for segment_start, segment_end, mix in segments:
            share_of_timeline = (segment_end - segment_start) / total_span
            segment_target = target_fraud_rows * share_of_timeline
            for typology, share in mix.items():
                builder = EPISODE_BUILDERS[typology]
                n_episodes = max(
                    1, round(segment_target * float(share) / MEAN_EPISODE_SIZE[typology])
                )
                for _ in range(n_episodes):
                    episode_start = int(
                        rng.integers(segment_start, max(segment_start + 1, segment_end))
                    )
                    episode_id = f"{typology[:2]}{next(counter):05d}"
                    rows.extend(
                        builder(
                            rng,
                            self.population,
                            typology_config[typology],
                            episode_start,
                            episode_id,
                        )
                    )

        if not rows:  # pragma: no cover
            return pd.DataFrame(columns=list(self._generate_legit_columns()))
        frame = pd.DataFrame(rows)
        # Episodes may overrun the timeline; clip them out rather than extend it.
        return frame[frame["event_ts_ms"] < end_ms].reset_index(drop=True)

    @staticmethod
    def _generate_legit_columns() -> tuple[str, ...]:
        return (
            "txn_id",
            "event_ts_ms",
            "card_id",
            "card_bin",
            "device_id",
            "ip",
            "email_id",
            "email_domain",
            "merchant_id",
            "mcc",
            "amount",
            "currency",
            "billing_country",
            "shipping_country",
            "channel",
            "entry_mode",
            "lat",
            "lon",
            "is_fraud",
            "fraud_type",
        )

    def _finalise(
        self, frame: pd.DataFrame, rng: np.random.Generator, end_ms: int | None = None
    ) -> pd.DataFrame:
        """Sort, de-duplicate timestamps, attach label availability."""
        frame = self._inject_friendly_fraud(rng, frame)
        frame = frame.sort_values("event_ts_ms", kind="stable").reset_index(drop=True)

        # Make event_ts a strict total order.  Ties would otherwise force both
        # feature paths to agree on a tie-break rule, which is a needless
        # source of parity bugs; production would break ties on txn_id.
        timestamps = frame["event_ts_ms"].to_numpy(dtype=np.int64)
        positions = np.arange(len(timestamps), dtype=np.int64)
        frame["event_ts_ms"] = np.maximum.accumulate(timestamps - positions) + positions
        if end_ms is not None:
            # Uniquification can nudge the very last rows past the timeline.
            frame = frame[frame["event_ts_ms"] < end_ms].reset_index(drop=True)

        labels_config = self.config.section("labels")
        lag_days = rng.integers(
            int(labels_config["chargeback_lag_days_min"]),
            int(labels_config["chargeback_lag_days_max"]) + 1,
            len(frame),
        )
        good_days = int(labels_config["good_confirmation_days"])
        label_lag_ms = np.where(
            frame["is_fraud"].to_numpy() == 1, lag_days * DAY_MS, good_days * DAY_MS
        )

        frame["event_ts"] = pd.to_datetime(frame["event_ts_ms"], unit="ms", utc=True)
        frame["label_available_ts"] = pd.to_datetime(
            frame["event_ts_ms"] + label_lag_ms, unit="ms", utc=True
        )
        frame["is_fraud"] = frame["is_fraud"].astype(np.int64)
        frame["fraud_type"] = (
            frame["fraud_type"].astype(object).where(frame["fraud_type"].notna(), None)
        )
        return frame[list(TRANSACTION_COLUMNS)].reset_index(drop=True)

    # ------------------------------------------------------------------
    # live stream
    # ------------------------------------------------------------------
    def iter_live(
        self,
        tps: float,
        duration_s: float,
        drift_after_s: float | None = None,
        time_compression: float = 240.0,
        seed: int | None = None,
        wall_clock: bool = True,
    ) -> Iterator[Transaction]:
        """Yield transactions at ``tps`` with wall-clock timestamps.

        Fraud episodes are time-compressed by ``time_compression`` so that a
        typology which unfolds over weeks (slow bleed) is visible in a
        two-minute demo.  ``drift_after_s`` switches to the drifted fraud mix.
        """
        rng = np.random.default_rng(self.config.seed + 7 if seed is None else seed)
        fraud_config = self.config.section("fraud")
        typology_config = self.config.section("typologies")
        base_mix = dict(fraud_config["mix"])
        drift_mix = dict(fraud_config["drift_mix"])
        fraud_rate = float(fraud_config["target_rate"])

        pending: list[tuple[float, int, dict[str, Any]]] = []
        tie_break = itertools.count()
        started = time.time()
        interval = 1.0 / max(tps, 1e-6)
        emitted = 0
        counter = itertools.count()

        while True:
            now = time.time()
            elapsed = now - started
            if elapsed >= duration_s:
                break

            drifted = drift_after_s is not None and elapsed >= drift_after_s
            mix = drift_mix if drifted else base_mix

            # Start a new fraud episode?  Expected fraud share is kept at the
            # configured rate by dividing by the mean episode size.
            typologies = list(mix.keys())
            weights = np.array([float(mix[name]) for name in typologies])
            weights = weights / weights.sum()
            mean_size = float(
                sum(w * MEAN_EPISODE_SIZE[t] for w, t in zip(weights, typologies, strict=True))
            )
            if rng.random() < fraud_rate / mean_size:
                typology = str(rng.choice(typologies, p=weights))
                episode = EPISODE_BUILDERS[typology](
                    rng,
                    self.population,
                    typology_config[typology],
                    0,
                    f"lv{next(counter):05d}",
                )
                base = min(row["event_ts_ms"] for row in episode)
                for row in episode:
                    offset_s = (row["event_ts_ms"] - base) / 1000.0 / time_compression
                    heapq.heappush(pending, (now + offset_s, next(tie_break), row))

            while pending and pending[0][0] <= now:
                _, _, row = heapq.heappop(pending)
                yield self._row_to_transaction(row, now)
                emitted += 1

            yield self._row_to_transaction(self._sample_live_legit(rng, next(counter)), now)
            emitted += 1

            if wall_clock:
                sleep_for = (started + emitted * interval) - time.time()
                if sleep_for > 0:
                    time.sleep(sleep_for)

    def _sample_live_legit(self, rng: np.random.Generator, index: int) -> dict[str, Any]:
        population = self.population
        activity = population.card_activity
        card_index = int(rng.choice(population.n_cards, p=activity / activity.sum()))
        merchant_index = int(
            population.card_preferred_merchants[card_index][
                rng.integers(0, population.card_preferred_merchants.shape[1])
            ]
            if rng.random() < 0.72
            else rng.integers(0, population.n_merchants)
        )
        amount = float(
            np.clip(
                np.exp(
                    np.log(population.card_median_amount[card_index])
                    + rng.normal(0.0, float(self.config.section("amounts")["txn_sigma"]))
                ),
                10.0,
                float(self.config.section("amounts")["max_amount"]),
            )
        )
        mcc = str(population.merchant_mcc[merchant_index])
        is_pos = mcc in POS_MCCS and rng.random() < 0.62
        return {
            "txn_id": f"live_{index:09d}",
            "event_ts_ms": 0,
            "card_id": str(population.card_ids[card_index]),
            "card_bin": str(population.card_bins[card_index]),
            "device_id": str(
                population.card_primary_device[card_index]
                if rng.random() < 0.88
                else population.card_secondary_device[card_index]
            ),
            "ip": str(
                population.card_ips[card_index][rng.integers(0, population.card_ips.shape[1])]
            ),
            "email_id": str(population.card_email_id[card_index]),
            "email_domain": str(population.card_email[card_index]),
            "merchant_id": str(population.merchant_ids[merchant_index]),
            "mcc": mcc,
            "amount": round(amount, 2),
            "currency": "INR",
            "billing_country": "IN",
            "shipping_country": "IN" if rng.random() > 0.015 else "SG",
            "channel": "pos" if is_pos else "ecom",
            "entry_mode": "chip" if is_pos else "ecom_keyed",
            "lat": float(population.card_lat[card_index]),
            "lon": float(population.card_lon[card_index]),
            "is_fraud": 0,
            "fraud_type": None,
        }

    @staticmethod
    def _row_to_transaction(row: dict[str, Any], now: float) -> Transaction:
        payload = dict(row)
        payload.pop("event_ts_ms", None)
        event_ts = datetime.fromtimestamp(now, tz=UTC)
        payload["event_ts"] = event_ts
        payload["label_available_ts"] = None
        return Transaction(**payload)
