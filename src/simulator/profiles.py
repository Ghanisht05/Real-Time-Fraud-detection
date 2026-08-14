"""Population model for the synthetic stream: cards, devices, merchants, geo.

The point of the population is that entities *overlap* in realistic ways --
devices shared across a household, IP pools shared across a city, merchants
with skewed popularity -- because those overlaps are what the identity-graph
and fan-out features are supposed to detect.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

# (name, latitude, longitude) - transactions are geo-stamped so that the
# impossible-travel rule has something real to fire on.
CITIES: tuple[tuple[str, float, float], ...] = (
    ("Mumbai", 19.0760, 72.8777),
    ("Delhi", 28.6139, 77.2090),
    ("Bengaluru", 12.9716, 77.5946),
    ("Hyderabad", 17.3850, 78.4867),
    ("Chennai", 13.0827, 80.2707),
    ("Kolkata", 22.5726, 88.3639),
    ("Pune", 18.5204, 73.8567),
    ("Ahmedabad", 23.0225, 72.5714),
    ("Jaipur", 26.9124, 75.7873),
    ("Lucknow", 26.8467, 80.9462),
    ("Kochi", 9.9312, 76.2673),
    ("Guwahati", 26.1445, 91.7362),
)

# Foreign locations used by the account-takeover typology.
FOREIGN_CITIES: tuple[tuple[str, str, float, float], ...] = (
    ("Singapore", "SG", 1.3521, 103.8198),
    ("Dubai", "AE", 25.2048, 55.2708),
    ("London", "GB", 51.5072, -0.1276),
    ("Kyiv", "UA", 50.4501, 30.5234),
    ("Lagos", "NG", 6.5244, 3.3792),
    ("Hong Kong", "HK", 22.3193, 114.1694),
)

# (mcc, label, popularity weight, intrinsic risk weight)
MCC_TABLE: tuple[tuple[str, str, float, float], ...] = (
    ("5411", "grocery", 18.0, 0.4),
    ("5812", "restaurants", 14.0, 0.6),
    ("5541", "fuel", 9.0, 0.7),
    ("5999", "misc_retail", 8.0, 1.0),
    ("4121", "ride_hailing", 7.5, 0.5),
    ("5732", "electronics", 5.0, 2.2),
    ("5651", "apparel", 6.0, 0.9),
    ("4899", "telecom_topup", 6.5, 2.6),
    ("5967", "direct_marketing", 2.0, 4.0),
    ("7995", "gambling", 1.2, 5.0),
    ("6051", "quasi_cash", 1.5, 4.5),
    ("5122", "pharma", 2.5, 3.0),
    ("4816", "digital_goods", 4.0, 3.5),
    ("5311", "department_store", 5.0, 0.8),
    ("4511", "airlines", 2.5, 1.6),
    ("7011", "hotels", 2.8, 1.4),
)

EMAIL_DOMAINS: tuple[tuple[str, float, float], ...] = (
    ("gmail.com", 40.0, 1.0),
    ("yahoo.com", 12.0, 1.3),
    ("outlook.com", 10.0, 1.1),
    ("hotmail.com", 8.0, 1.4),
    ("rediffmail.com", 6.0, 1.2),
    ("protonmail.com", 3.0, 2.4),
    ("icloud.com", 7.0, 0.8),
    ("mailinator.com", 1.0, 6.0),
    ("corp.example.in", 5.0, 0.5),
    ("tempmail.io", 0.8, 7.0),
)

CARD_BINS: tuple[str, ...] = (
    "411111",
    "424242",
    "451234",
    "512345",
    "522222",
    "601199",
    "622018",
    "652345",
    "379354",
    "356677",
)

# BINs the rules engine blocklists (prepaid/known-abused ranges).
BLOCKLISTED_BINS: tuple[str, ...] = ("601199",)


@dataclass(frozen=True)
class Population:
    """Vectorised entity tables.  Index position is the entity id."""

    # Cards
    card_ids: npt.NDArray[Any]
    card_bins: npt.NDArray[Any]
    card_lat: npt.NDArray[Any]
    card_lon: npt.NDArray[Any]
    card_city: npt.NDArray[Any]
    card_median_amount: npt.NDArray[Any]
    card_activity: npt.NDArray[Any]
    card_email: npt.NDArray[Any]
    card_email_id: npt.NDArray[Any]
    card_primary_device: npt.NDArray[Any]
    card_secondary_device: npt.NDArray[Any]
    card_ips: npt.NDArray[Any]  # (n_cards, ip_pool_size)
    card_preferred_merchants: npt.NDArray[Any]  # (n_cards, n_preferred)
    card_is_premium: npt.NDArray[Any]

    # Merchants
    merchant_ids: npt.NDArray[Any]
    merchant_mcc: npt.NDArray[Any]
    merchant_lat: npt.NDArray[Any]
    merchant_lon: npt.NDArray[Any]
    merchant_popularity: npt.NDArray[Any]
    merchant_risk: npt.NDArray[Any]

    # Shared device / ip pools used to create genuine graph structure
    device_pool: npt.NDArray[Any]

    @property
    def n_cards(self) -> int:
        return int(self.card_ids.shape[0])

    @property
    def n_merchants(self) -> int:
        return int(self.merchant_ids.shape[0])


def _weighted_choice(
    rng: np.random.Generator, weights: npt.NDArray[Any], size: int
) -> npt.NDArray[Any]:
    probabilities = weights / weights.sum()
    return rng.choice(len(weights), size=size, p=probabilities)


def build_population(
    rng: np.random.Generator,
    n_cards: int,
    n_merchants: int,
    ips_per_card_mean: float,
    premium_card_share: float,
    card_median_mu: float,
    card_median_sigma: float,
    premium_median_mu: float,
    shared_device_rate: float = 0.10,
    shared_email_rate: float = 0.06,
    nat_ip_rate: float = 0.03,
) -> Population:
    """Build a deterministic entity population for the given RNG."""

    # --- cards -----------------------------------------------------------
    card_ids = np.array([f"card_{index:07d}" for index in range(n_cards)], dtype=object)
    card_bins = np.array(CARD_BINS, dtype=object)[
        _weighted_choice(
            rng, np.array([12.0, 12.0, 9.0, 14.0, 13.0, 0.3, 11.0, 9.0, 5.0, 6.0]), n_cards
        )
    ]

    city_weights = np.array([18.0, 16.0, 15.0, 9.0, 9.0, 8.0, 7.0, 6.0, 4.0, 4.0, 3.0, 2.0])
    city_index = _weighted_choice(rng, city_weights, n_cards)
    city_lat = np.array([entry[1] for entry in CITIES])
    city_lon = np.array([entry[2] for entry in CITIES])
    card_lat = city_lat[city_index] + rng.normal(0.0, 0.06, n_cards)
    card_lon = city_lon[city_index] + rng.normal(0.0, 0.06, n_cards)
    card_city = np.array([CITIES[index][0] for index in city_index], dtype=object)

    is_premium = rng.random(n_cards) < premium_card_share
    median_mu = np.where(is_premium, premium_median_mu, card_median_mu)
    card_median_amount = np.exp(rng.normal(median_mu, card_median_sigma))

    # Activity is heavy-tailed: a few cards transact far more than the rest.
    card_activity = rng.lognormal(0.0, 0.85, n_cards)

    email_weights = np.array([entry[1] for entry in EMAIL_DOMAINS])
    email_index = _weighted_choice(rng, email_weights, n_cards)
    card_email = np.array([EMAIL_DOMAINS[index][0] for index in email_index], dtype=object)
    # Email *accounts* are the graph node.  The pool is slightly smaller than
    # the card population so that households genuinely share an account.
    n_email_accounts = max(1, int(n_cards * (1.0 - shared_email_rate)))
    account_index = rng.integers(0, n_email_accounts, n_cards)
    card_email_id = np.array(
        [
            f"em_{account:07d}@{domain}"
            for account, domain in zip(account_index, card_email, strict=True)
        ],
        dtype=object,
    )

    # Most cards own their device outright.  Only a minority share one (family
    # phone, shared kiosk).  This matters: if devices were drawn uniformly from
    # a pool the size of the portfolio, the identity graph would percolate into
    # a single giant component and every graph feature would be constant.
    primary_device = np.array([f"dev_{index:07d}" for index in range(n_cards)], dtype=object)
    n_shared_devices = max(1, int(n_cards * shared_device_rate * 0.6))
    shared_devices = np.array(
        [f"dev_shr_{index:06d}" for index in range(n_shared_devices)], dtype=object
    )
    has_secondary = rng.random(n_cards) < shared_device_rate
    secondary_device = np.where(
        has_secondary, shared_devices[rng.integers(0, n_shared_devices, n_cards)], primary_device
    )
    device_pool = np.concatenate([primary_device, shared_devices])

    # IPs: mostly card-specific, with a small shared NAT pool (public wifi,
    # carrier-grade NAT) that produces the high-degree hubs the graph code
    # explicitly suppresses.
    ip_pool_size = max(2, round(ips_per_card_mean))
    card_ips = np.empty((n_cards, ip_pool_size), dtype=object)
    n_nat_blocks = max(1, int(n_cards * nat_ip_rate))
    for column in range(ip_pool_size):
        use_nat = rng.random(n_cards) < nat_ip_rate
        nat_block = rng.integers(0, n_nat_blocks, n_cards)
        card_ips[:, column] = [
            f"172.16.{block % 256}.{block // 256 % 256}"
            if nat
            # Otherwise derive the address from the card index so that a
            # card's own IPs are genuinely its own -- random hosts inside a
            # small range collide constantly and fake a dense graph.
            else f"10.{100 + column}.{index // 256 % 256}.{index % 256}"
            for index, (nat, block) in enumerate(zip(use_nat, nat_block, strict=True))
        ]

    # --- merchants -------------------------------------------------------
    merchant_ids = np.array([f"mch_{index:06d}" for index in range(n_merchants)], dtype=object)
    mcc_weights = np.array([entry[2] for entry in MCC_TABLE])
    mcc_index = _weighted_choice(rng, mcc_weights, n_merchants)
    merchant_mcc = np.array([MCC_TABLE[index][0] for index in mcc_index], dtype=object)
    merchant_risk = np.array([MCC_TABLE[index][3] for index in mcc_index])

    merchant_city = _weighted_choice(rng, city_weights, n_merchants)
    merchant_lat = city_lat[merchant_city] + rng.normal(0.0, 0.08, n_merchants)
    merchant_lon = city_lon[merchant_city] + rng.normal(0.0, 0.08, n_merchants)
    # Zipf-like popularity: a handful of merchants carry most of the volume.
    merchant_popularity = 1.0 / np.power(np.arange(1, n_merchants + 1), 0.85)
    rng.shuffle(merchant_popularity)

    n_preferred = 8
    preferred = rng.choice(
        n_merchants,
        size=(n_cards, n_preferred),
        p=merchant_popularity / merchant_popularity.sum(),
    )

    return Population(
        card_ids=card_ids,
        card_bins=card_bins,
        card_lat=card_lat,
        card_lon=card_lon,
        card_city=card_city,
        card_median_amount=card_median_amount,
        card_activity=card_activity,
        card_email=card_email,
        card_email_id=card_email_id,
        card_primary_device=primary_device,
        card_secondary_device=secondary_device,
        card_ips=card_ips,
        card_preferred_merchants=preferred,
        card_is_premium=is_premium,
        merchant_ids=merchant_ids,
        merchant_mcc=merchant_mcc,
        merchant_lat=merchant_lat,
        merchant_lon=merchant_lon,
        merchant_popularity=merchant_popularity,
        merchant_risk=merchant_risk,
        device_pool=device_pool,
    )


def haversine_km(
    lat1: npt.NDArray[Any] | float,
    lon1: npt.NDArray[Any] | float,
    lat2: npt.NDArray[Any] | float,
    lon2: npt.NDArray[Any] | float,
) -> npt.NDArray[Any]:
    """Great-circle distance in kilometres.  Used by geo features and rules."""
    radius = 6371.0088
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    delta_phi = phi2 - phi1
    delta_lambda = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(delta_phi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2.0) ** 2
    return np.asarray(2.0 * radius * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))
