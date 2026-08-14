"""Shared fixtures.

The fixtures build a *small* but structurally complete world: enough days for
the 24h/7d windows to be non-trivial, enough cards for entity sharing, and all
four fraud typologies present.  Anything bigger makes the parity test too slow
to run on every commit, which would defeat the point of having it.
"""

from __future__ import annotations

import copy
from typing import Any

import pandas as pd
import pytest

from core.config import load_yaml
from features.definitions import get_registry
from simulator.generator import SimulatorConfig, TransactionSimulator

SMALL_WORLD: dict[str, Any] = {
    "population": {"cards": 700, "merchants": 60},
    "volume": {"transactions_per_day": 1500},
    "fraud": {"target_rate": 0.02},
    # Chargebacks are compressed so that labels actually land inside a 10-day
    # fixture.  The *semantics* of label lag are unchanged -- features still
    # may only use chargebacks that had landed -- only the delay is shorter.
    "labels": {
        "chargeback_lag_days_min": 1,
        "chargeback_lag_days_max": 3,
        "good_confirmation_days": 3,
    },
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


@pytest.fixture(scope="session")
def simulator_config() -> SimulatorConfig:
    raw = _merge(load_yaml("configs/simulator.yaml"), SMALL_WORLD)
    return SimulatorConfig(raw=raw, seed=int(raw["seed"]))


@pytest.fixture(scope="session")
def simulator(simulator_config: SimulatorConfig) -> TransactionSimulator:
    return TransactionSimulator(simulator_config)


@pytest.fixture(scope="session")
def history(simulator: TransactionSimulator) -> pd.DataFrame:
    """~10 days of transactions with every typology represented."""
    return simulator.generate_history(days=10)


@pytest.fixture(scope="session")
def registry():  # type: ignore[no-untyped-def]
    return get_registry()
