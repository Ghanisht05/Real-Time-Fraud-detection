"""THE GATE: offline (DuckDB) and online (Redis) features must be identical.

The test replays a held-out day transaction by transaction through the online
path -- reading features *before* the write, exactly as the service does -- and
compares every value against the DuckDB materialisation of the same day.

If this fails, the model is being trained on numbers that serving will never
reproduce, and nothing downstream is trustworthy.  So it fails the build.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.schema import Transaction
from features.definitions import FeatureKind, get_registry
from features.offline import OfflineMaterialiser, build_snapshot_for_day
from features.online import OnlineFeatureStore
from features.store import new_isolated_redis
from features.target_encoding import fit_target_encoding

# Absolute tolerance dominates near zero; relative tolerance covers the large
# running sums, where the two engines accumulate in a different order.
RTOL = 1e-6
ATOL = 1e-6


def _to_transaction(row: pd.Series) -> Transaction:
    payload = {
        key: row[key]
        for key in (
            "txn_id",
            "event_ts",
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
            "label_available_ts",
        )
    }
    payload["fraud_type"] = payload["fraud_type"] if pd.notna(payload["fraud_type"]) else None
    payload["label_available_ts"] = (
        payload["label_available_ts"] if pd.notna(payload["label_available_ts"]) else None
    )
    return Transaction(**payload)


@pytest.fixture(scope="module")
def parity_setup(history: pd.DataFrame):  # type: ignore[no-untyped-def]
    """Offline features for everything, plus an online store primed to the
    start of the held-out day."""
    registry = get_registry()
    frame = history.sort_values("event_ts", kind="stable").reset_index(drop=True)

    # Hold out the last full UTC day.
    days = pd.to_datetime(frame["event_ts"], utc=True).dt.floor("D")
    holdout_day = days.max()
    history_mask = days < holdout_day
    holdout_mask = days == holdout_day
    assert bool(history_mask.any()) and bool(holdout_mask.any())

    # Published artefacts both paths share: the target-encoding table is fitted
    # on history only, the graph snapshot is the one for the held-out day.
    te_table = fit_target_encoding(
        frame[history_mask],
        list(registry.target_encoding_config["columns"]),
        smoothing=float(registry.target_encoding_config["smoothing"]),
        cutoff=holdout_day,
    )
    snapshot = build_snapshot_for_day(frame, holdout_day, registry)

    offline = OfflineMaterialiser(registry).materialise(frame, target_encoding=te_table)
    offline = offline.set_index("txn_id")

    client = new_isolated_redis()
    store = OnlineFeatureStore(client, registry, target_encoding=te_table)
    store.publish_target_encoding(te_table)
    store.publish_graph_snapshot(snapshot, str(holdout_day.date()))

    for _, row in frame[history_mask].iterrows():
        store.update(_to_transaction(row))

    return registry, store, offline, frame[holdout_mask]


def test_online_matches_offline_on_held_out_day(parity_setup) -> None:  # type: ignore[no-untyped-def]
    registry, store, offline, holdout = parity_setup

    mismatches: list[str] = []
    checked = 0
    for _, row in holdout.iterrows():
        txn = _to_transaction(row)
        online_features = store.compute(txn)
        expected = offline.loc[txn.txn_id]
        for name in registry.names:
            actual_value = float(online_features[name])
            expected_value = float(expected[name])
            if not np.isclose(actual_value, expected_value, rtol=RTOL, atol=ATOL):
                mismatches.append(
                    f"{txn.txn_id} {name}: online={actual_value!r} offline={expected_value!r}"
                )
        checked += 1
        store.update(txn)  # the service writes only after it has decided

    assert checked > 100, f"held-out day too small to be meaningful ({checked} rows)"
    assert not mismatches, (
        f"{len(mismatches)} feature mismatches across {checked} transactions; first 20:\n"
        + "\n".join(mismatches[:20])
    )


def test_parity_covers_every_feature_family(parity_setup) -> None:  # type: ignore[no-untyped-def]
    """A parity test that silently skipped a family would be worthless."""
    registry, _, offline, _ = parity_setup
    covered = {spec.kind for spec in registry.specs}
    assert covered == set(FeatureKind), "some feature family is not represented in the registry"
    for spec in registry.specs:
        assert spec.name in offline.columns, f"{spec.name} missing from the offline table"


def test_no_feature_is_constant_on_the_holdout(parity_setup) -> None:  # type: ignore[no-untyped-def]
    """Guards against a feature that is trivially equal because it is always 0."""
    registry, _, offline, holdout = parity_setup
    holdout_features = offline.loc[holdout["txn_id"].tolist()]
    constant = [
        name
        for name in registry.names
        if holdout_features[name].nunique(dropna=False) <= 1
        # Legitimately constant on one UTC day, or genuinely rare on a small
        # fixture -- not evidence of a broken materialiser.
        and name
        not in {
            "dow_sin",
            "dow_cos",
            "is_high_risk_mcc",
            "is_new_card",
            "te_billing_country",
            "graph_component_fraud_rate",
        }
    ]
    assert not constant, f"features with no variation on the held-out day: {constant}"
