"""Injectable fraud typologies.

Each function emits a list of canonical transaction rows for one *episode*.
Episodes are what makes the demo watchable: a static dataset cannot show you
a card-testing burst unfolding in real time.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from simulator.profiles import CITIES, FOREIGN_CITIES, Population

HOUR_MS = 3_600_000
DAY_MS = 86_400_000

# Card-testing episodes are run by a small number of crews that reuse their
# infrastructure.  That reuse is exactly what the identity graph is meant to
# surface, so the simulator has to produce it.
N_FRAUD_RINGS = 12


def _ring_of(episode_id: str) -> int:
    digits = "".join(character for character in episode_id if character.isdigit())
    return (int(digits) if digits else 0) % N_FRAUD_RINGS


def _row(
    *,
    txn_id: str,
    ts_ms: int,
    card_index: int,
    merchant_index: int,
    amount: float,
    device_id: str,
    ip: str,
    email_id: str,
    lat: float,
    lon: float,
    channel: str,
    entry_mode: str,
    population: Population,
    billing_country: str = "IN",
    shipping_country: str = "IN",
    is_fraud: int = 1,
    fraud_type: str | None = None,
) -> dict[str, Any]:
    return {
        "txn_id": txn_id,
        "event_ts_ms": int(ts_ms),
        "card_id": str(population.card_ids[card_index]),
        "card_bin": str(population.card_bins[card_index]),
        "device_id": device_id,
        "ip": ip,
        "email_id": email_id,
        "email_domain": email_id.split("@")[-1],
        "merchant_id": str(population.merchant_ids[merchant_index]),
        "mcc": str(population.merchant_mcc[merchant_index]),
        "amount": round(float(amount), 2),
        "currency": "INR",
        "billing_country": billing_country,
        "shipping_country": shipping_country,
        "channel": channel,
        "entry_mode": entry_mode,
        "lat": float(lat),
        "lon": float(lon),
        "is_fraud": is_fraud,
        "fraud_type": fraud_type,
    }


def card_testing_episode(
    rng: np.random.Generator,
    population: Population,
    config: dict[str, Any],
    start_ms: int,
    episode_id: str,
) -> list[dict[str, Any]]:
    """Burst of small-value auths on one card/device across many merchants.

    Signature it should leave: high 1h velocity, high merchant fan-out on the
    card, one device suddenly touching several cards, tiny amounts.
    """
    n_txns = int(rng.integers(config["min_txns"], config["max_txns"] + 1))
    burst_ms = int(config["burst_minutes"]) * 60_000

    # The attacker holds a small set of stolen cards and reuses crew infrastructure.
    n_cards = int(rng.integers(1, 4))
    card_indices = rng.integers(0, population.n_cards, n_cards)
    ring = _ring_of(episode_id)
    attacker_device = f"dev_ring{ring:02d}_{int(rng.integers(0, 3))}"
    attacker_ip = f"185.{ring}.{rng.integers(0, 4)}.{rng.integers(1, 250)}"
    attacker_email = f"em_ring{ring:02d}_{int(rng.integers(0, 3))}@tempmail.io"

    offsets = np.sort(rng.uniform(0, burst_ms, n_txns))
    merchant_indices = rng.choice(
        population.n_merchants,
        size=n_txns,
        p=population.merchant_popularity / population.merchant_popularity.sum(),
    )

    rows: list[dict[str, Any]] = []
    for index in range(n_txns):
        card_index = int(card_indices[index % n_cards])
        merchant_index = int(merchant_indices[index])
        amount = float(rng.uniform(config["amount_min"], config["amount_max"]))
        rows.append(
            _row(
                txn_id=f"ct_{episode_id}_{index:03d}",
                ts_ms=start_ms + int(offsets[index]),
                card_index=card_index,
                merchant_index=merchant_index,
                amount=amount,
                device_id=attacker_device,
                ip=attacker_ip,
                email_id=attacker_email,
                lat=float(population.merchant_lat[merchant_index]),
                lon=float(population.merchant_lon[merchant_index]),
                channel="ecom",
                entry_mode="ecom_keyed",
                population=population,
                fraud_type="card_testing",
            )
        )
    return rows


def account_takeover_episode(
    rng: np.random.Generator,
    population: Population,
    config: dict[str, Any],
    start_ms: int,
    episode_id: str,
) -> list[dict[str, Any]]:
    """Device + shipping address change, then escalating spend.

    Signature: new device on an established card, foreign shipping country,
    amount far above the card's own trailing distribution, impossible travel.
    """
    n_txns = int(rng.integers(config["min_txns"], config["max_txns"] + 1))
    window_ms = int(config["window_hours"]) * HOUR_MS
    card_index = int(rng.integers(0, population.n_cards))

    # Only some takeovers ship abroad; a domestic one is much harder to spot,
    # and a model trained only on the obvious kind would flatter itself.
    ships_abroad = bool(rng.random() < float(config.get("foreign_share", 0.55)))
    if ships_abroad:
        _, country, foreign_lat, foreign_lon = FOREIGN_CITIES[
            int(rng.integers(0, len(FOREIGN_CITIES)))
        ]
    else:
        country = "IN"
        city = CITIES[int(rng.integers(0, len(CITIES)))]
        foreign_lat, foreign_lon = city[1], city[2]

    takeover_device = f"dev_ato_{episode_id}"
    takeover_ip = f"45.{rng.integers(0, 256)}.{rng.integers(0, 256)}.{rng.integers(1, 250)}"

    offsets = np.sort(rng.uniform(0, window_ms, n_txns))
    # Amounts scale off the victim's *own* spending level, so they overlap with
    # the upper tail of legitimate behaviour instead of being trivially large.
    baseline = float(population.card_median_amount[card_index])
    escalation = np.linspace(0.15, 1.0, n_txns) ** 1.6
    multiplier = float(config.get("multiplier_min", 2.5)) + escalation * (
        float(config.get("multiplier_max", 18.0)) - float(config.get("multiplier_min", 2.5))
    )
    amounts = np.clip(
        baseline * multiplier * rng.uniform(0.7, 1.4, n_txns),
        float(config["amount_min"]),
        float(config["amount_max"]),
    )

    high_risk_merchants = np.where(population.merchant_risk >= 3.0)[0]
    if high_risk_merchants.size == 0:  # pragma: no cover - config guarantees some
        high_risk_merchants = np.arange(population.n_merchants)

    rows: list[dict[str, Any]] = []
    for index in range(n_txns):
        # Not every takeover cashes out at a high-risk merchant.
        merchant_index = int(
            rng.choice(high_risk_merchants)
            if rng.random() < 0.6
            else rng.integers(0, population.n_merchants)
        )
        rows.append(
            _row(
                txn_id=f"ato_{episode_id}_{index:03d}",
                ts_ms=start_ms + int(offsets[index]),
                card_index=card_index,
                merchant_index=merchant_index,
                amount=float(amounts[index]),
                device_id=takeover_device,
                ip=takeover_ip,
                email_id=str(population.card_email_id[card_index]),
                lat=foreign_lat + float(rng.normal(0.0, 0.05)),
                lon=foreign_lon + float(rng.normal(0.0, 0.05)),
                channel="ecom",
                entry_mode="ecom_keyed",
                population=population,
                billing_country="IN",
                shipping_country=country,
                fraud_type="account_takeover",
            )
        )
    return rows


def merchant_collusion_episode(
    rng: np.random.Generator,
    population: Population,
    config: dict[str, Any],
    start_ms: int,
    episode_id: str,
) -> list[dict[str, Any]]:
    """One merchant pushing through fraudulent auths from many cards.

    Signature: merchant-level velocity and chargeback rate, not card-level --
    which is exactly why merchant target encoding and merchant velocity
    features exist.
    """
    n_txns = int(rng.integers(config["min_txns"], config["max_txns"] + 1))
    window_ms = int(config["window_days"]) * DAY_MS
    merchant_index = int(rng.integers(0, population.n_merchants))

    offsets = np.sort(rng.uniform(0, window_ms, n_txns))
    card_indices = rng.integers(0, population.n_cards, n_txns)
    amounts = rng.uniform(config["amount_min"], config["amount_max"], n_txns)

    rows: list[dict[str, Any]] = []
    for index in range(n_txns):
        card_index = int(card_indices[index])
        rows.append(
            _row(
                txn_id=f"mc_{episode_id}_{index:03d}",
                ts_ms=start_ms + int(offsets[index]),
                card_index=card_index,
                merchant_index=merchant_index,
                amount=float(amounts[index]),
                device_id=str(population.card_primary_device[card_index]),
                ip=str(population.card_ips[card_index][0]),
                email_id=str(population.card_email_id[card_index]),
                lat=float(population.merchant_lat[merchant_index]),
                lon=float(population.merchant_lon[merchant_index]),
                channel="ecom",
                entry_mode="ecom_keyed",
                population=population,
                fraud_type="merchant_collusion",
            )
        )
    return rows


def slow_bleed_episode(
    rng: np.random.Generator,
    population: Population,
    config: dict[str, Any],
    start_ms: int,
    episode_id: str,
) -> list[dict[str, Any]]:
    """Repeated charges deliberately parked just under a known rule threshold.

    This is the typology a pure rules engine cannot catch, which is the point
    of the hybrid rules + model comparison.
    """
    n_txns = int(rng.integers(config["min_txns"], config["max_txns"] + 1))
    window_ms = int(config["window_days"]) * DAY_MS
    card_index = int(rng.integers(0, population.n_cards))
    threshold = float(config["threshold"])

    merchant_choices = rng.choice(population.n_merchants, size=int(rng.integers(1, 4)))
    offsets = np.sort(rng.uniform(0, window_ms, n_txns))
    undercut = rng.uniform(config["undercut_min"], config["undercut_max"], n_txns)

    rows: list[dict[str, Any]] = []
    for index in range(n_txns):
        merchant_index = int(rng.choice(merchant_choices))
        rows.append(
            _row(
                txn_id=f"sb_{episode_id}_{index:03d}",
                ts_ms=start_ms + int(offsets[index]),
                card_index=card_index,
                merchant_index=merchant_index,
                amount=float(threshold * undercut[index]),
                device_id=str(population.card_secondary_device[card_index]),
                ip=str(population.card_ips[card_index][-1]),
                email_id=str(population.card_email_id[card_index]),
                lat=float(population.card_lat[card_index]),
                lon=float(population.card_lon[card_index]),
                channel="ecom",
                entry_mode="ecom_keyed",
                population=population,
                fraud_type="slow_bleed",
            )
        )
    return rows


EPISODE_BUILDERS = {
    "card_testing": card_testing_episode,
    "account_takeover": account_takeover_episode,
    "merchant_collusion": merchant_collusion_episode,
    "slow_bleed": slow_bleed_episode,
}

# Rough episode sizes, used to convert a target fraud *rate* into an episode count.
MEAN_EPISODE_SIZE = {
    "card_testing": 33.0,
    "account_takeover": 7.5,
    "merchant_collusion": 72.0,
    "slow_bleed": 13.0,
}
