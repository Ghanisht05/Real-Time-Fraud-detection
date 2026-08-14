"""The simulator has to produce data the rest of the system can trust."""

from __future__ import annotations

import pandas as pd
import pytest

from core.schema import TRANSACTION_COLUMNS, FraudType
from simulator.generator import TransactionSimulator


def test_schema_and_ordering(history: pd.DataFrame) -> None:
    assert list(history.columns) == list(TRANSACTION_COLUMNS)
    timestamps = pd.to_datetime(history["event_ts"], utc=True)
    assert timestamps.is_monotonic_increasing


def test_event_timestamps_are_a_strict_total_order(history: pd.DataFrame) -> None:
    """Ties would force both feature paths to agree on a tie-break rule."""
    milliseconds = pd.to_datetime(history["event_ts"], utc=True).astype("int64") // 1_000_000
    assert milliseconds.is_unique
    assert history["txn_id"].is_unique


def test_all_four_typologies_present(history: pd.DataFrame) -> None:
    present = set(history.loc[history["is_fraud"] == 1, "fraud_type"].dropna())
    assert present == {item.value for item in FraudType}


def test_fraud_rate_is_realistic(history: pd.DataFrame) -> None:
    rate = float(history["is_fraud"].mean())
    assert 0.001 < rate < 0.05, f"fraud rate {rate:.4%} is not card-portfolio-like"


def test_labels_are_never_available_before_the_event(history: pd.DataFrame) -> None:
    event = pd.to_datetime(history["event_ts"], utc=True)
    available = pd.to_datetime(history["label_available_ts"], utc=True)
    assert (available > event).all(), "a chargeback cannot land before the authorisation"


def test_typology_signatures(history: pd.DataFrame) -> None:
    fraud = history[history["is_fraud"] == 1]
    legit = history[history["is_fraud"] == 0]

    card_testing = fraud[fraud["fraud_type"] == "card_testing"]
    assert card_testing["amount"].mean() < legit["amount"].mean(), (
        "card testing should be low-value"
    )

    takeover = fraud[fraud["fraud_type"] == "account_takeover"]
    assert takeover["amount"].mean() > legit["amount"].mean(), "ATO should be high-value"
    # Only some takeovers ship abroad (configs/simulator.yaml: foreign_share).
    # A domestic takeover is the hard case and must be represented.
    foreign_share = float((takeover["shipping_country"] != "IN").mean())
    assert 0.2 < foreign_share < 0.9, f"ATO foreign share {foreign_share:.2f} looks degenerate"

    collusion = fraud[fraud["fraud_type"] == "merchant_collusion"]
    # A colluding merchant concentrates fraud on very few merchant ids.
    assert collusion["merchant_id"].nunique() < max(2, len(collusion) / 5)

    slow_bleed = fraud[fraud["fraud_type"] == "slow_bleed"]
    if len(slow_bleed):
        assert (slow_bleed["amount"] < 5000.0).all(), (
            "slow bleed must stay under the rule threshold"
        )


def test_generation_is_deterministic(simulator: TransactionSimulator) -> None:
    left = simulator.generate_history(days=3)
    right = simulator.generate_history(days=3)
    pd.testing.assert_frame_equal(left, right)


def test_diurnal_curve_exists(history: pd.DataFrame) -> None:
    by_hour = pd.to_datetime(history["event_ts"], utc=True).dt.hour.value_counts()
    assert by_hour.max() > 1.5 * by_hour.min(), "volume should not be flat across the day"


def test_live_stream_emits_transactions(simulator: TransactionSimulator) -> None:
    stream = simulator.iter_live(tps=200.0, duration_s=0.4, wall_clock=False)
    transactions = list(stream)
    assert len(transactions) > 10
    assert all(txn.event_ts is not None for txn in transactions)
    assert {txn.txn_id for txn in transactions}.__len__() == len(transactions)


@pytest.mark.parametrize("drift_day", [12])
def test_drift_changes_the_fraud_mix(simulator: TransactionSimulator, drift_day: int) -> None:
    """The drifted mix must be visible in the labels, or `make drift` proves nothing.

    Episodes that span days (collusion runs for ~9) straddle the boundary, so
    the comparison needs a window wide enough for the mix to dominate that
    smearing -- hence 24 days rather than a handful.
    """
    frame = simulator.generate_history(days=24, drift_after_day=drift_day)
    timestamps = pd.to_datetime(frame["event_ts"], utc=True)
    boundary = timestamps.min() + pd.Timedelta(days=drift_day)
    # Compare the settled regimes, skipping the episodes straddling the switch.
    before = frame[(timestamps < boundary - pd.Timedelta(days=1)) & (frame["is_fraud"] == 1)]
    after = frame[(timestamps > boundary + pd.Timedelta(days=2)) & (frame["is_fraud"] == 1)]
    before_share = float((before["fraud_type"] == "account_takeover").mean())
    after_share = float((after["fraud_type"] == "account_takeover").mean())
    assert after_share > before_share, (
        f"account takeover share did not rise after the drift: {before_share:.3f} -> {after_share:.3f}"
    )
