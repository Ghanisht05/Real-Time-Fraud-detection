"""Adapter for the IEEE-CIS Fraud Detection dataset (Kaggle).

The rest of the system only knows :class:`core.schema.Transaction`, so adding a
real dataset means writing a mapping, not touching the pipeline.

    kaggle competitions download -c ieee-fraud-detection -p data/raw/ieee
    unzip -d data/raw/ieee data/raw/ieee/ieee-fraud-detection.zip
    python -m data.ieee_cis --input data/raw/ieee --out raw/transactions.parquet
    make features && make train

Mapping notes (and their consequences, which are honest limitations):

* IEEE-CIS has ``TransactionDT``, seconds from an undisclosed reference point.
  It is anchored to a synthetic epoch; the *ordering* is real, the wall-clock is
  not, so hour-of-day features are only meaningful up to that offset.
* There is no true card identifier. ``card1..card6`` plus ``addr1`` is the
  conventional proxy and is what is used here.
* ``P_emaildomain`` is a domain, not an account, so the identity graph loses its
  email node (see DESIGN.md §4 for why a domain must not be a graph node).
  Device is proxied by ``DeviceInfo`` + ``id_30/id_31`` where identity data is
  present.
* There is no IP column, no geolocation, and no chargeback timestamp, so the
  geo, impossible-travel and label-lag features degrade to constants. The
  simulator exists precisely because those columns do not.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from core.logging_setup import get_logger
from core.schema import TRANSACTION_COLUMNS
from data.duckdb_io import write_parquet

LOG = get_logger(__name__)

# IEEE-CIS anchors TransactionDT to an undisclosed reference; this is the
# community-standard choice and only shifts the clock, never the ordering.
REFERENCE_EPOCH = pd.Timestamp("2017-11-30", tz="UTC")
CHARGEBACK_LAG_DAYS = 30


def _stable_id(prefix: str, values: pd.DataFrame) -> pd.Series:
    joined = values.astype(str).agg("|".join, axis=1)
    return joined.map(
        lambda text: f"{prefix}_{hashlib.blake2b(text.encode(), digest_size=6).hexdigest()}"
    )


def load(input_dir: str | Path, nrows: int | None = None) -> pd.DataFrame:
    directory = Path(input_dir)
    transactions_path = directory / "train_transaction.csv"
    if not transactions_path.exists():
        raise FileNotFoundError(
            f"{transactions_path} not found. Download the Kaggle competition data first "
            "(see the module docstring); the simulator is the default source and needs no download."
        )
    transactions = pd.read_csv(transactions_path, nrows=nrows)
    identity_path = directory / "train_identity.csv"
    if identity_path.exists():
        identity = pd.read_csv(identity_path)
        transactions = transactions.merge(identity, on="TransactionID", how="left")

    LOG.info("ieee_cis_loaded", rows=len(transactions), columns=int(transactions.shape[1]))
    return transactions


def to_canonical(raw: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame(index=raw.index)
    frame["txn_id"] = "ieee_" + raw["TransactionID"].astype(str)
    frame["event_ts"] = REFERENCE_EPOCH + pd.to_timedelta(raw["TransactionDT"], unit="s")

    card_columns = [
        column for column in ("card1", "card2", "card3", "card5", "addr1") if column in raw
    ]
    frame["card_id"] = _stable_id("card", raw[card_columns])
    frame["card_bin"] = raw["card1"].fillna(0).astype(int).astype(str).str.zfill(6).str[:6]

    device_columns = [
        column for column in ("DeviceInfo", "DeviceType", "id_30", "id_31") if column in raw
    ]
    frame["device_id"] = _stable_id("dev", raw[device_columns]) if device_columns else "dev_unknown"
    # No IP column exists; the closest proxy is the billing address region.
    frame["ip"] = _stable_id("ip", raw[[column for column in ("addr1", "addr2") if column in raw]])

    email_domain = raw.get("P_emaildomain", pd.Series("unknown", index=raw.index)).fillna("unknown")
    frame["email_domain"] = email_domain
    # Domain only -- there is no account identity in this dataset.
    frame["email_id"] = "acct_" + frame["card_id"].str.slice(5) + "@" + email_domain

    frame["merchant_id"] = _stable_id(
        "mch", raw[[column for column in ("ProductCD", "card4", "R_emaildomain") if column in raw]]
    )
    frame["mcc"] = raw.get("ProductCD", pd.Series("W", index=raw.index)).fillna("W").astype(str)
    frame["amount"] = raw["TransactionAmt"].astype(float)
    frame["currency"] = "USD"
    frame["billing_country"] = (
        raw.get("card6", pd.Series("US", index=raw.index))
        .fillna("US")
        .astype(str)
        .str[:2]
        .str.upper()
    )
    frame["shipping_country"] = frame["billing_country"]
    frame["channel"] = np.where(raw.get("ProductCD", "W") == "C", "pos", "ecom")
    frame["entry_mode"] = np.where(frame["channel"] == "pos", "chip", "ecom_keyed")
    # No geolocation in this dataset: geo features degrade to constants.
    frame["lat"] = 0.0
    frame["lon"] = 0.0

    frame["is_fraud"] = raw["isFraud"].astype(int)
    frame["fraud_type"] = None
    frame["label_available_ts"] = frame["event_ts"] + pd.Timedelta(days=CHARGEBACK_LAG_DAYS)

    frame = frame.sort_values("event_ts", kind="stable").reset_index(drop=True)

    # The pipeline requires event timestamps to be a strict total order.
    milliseconds = (frame["event_ts"].astype("int64") // 1_000_000).to_numpy()
    positions = np.arange(len(milliseconds), dtype=np.int64)
    frame["event_ts"] = pd.to_datetime(
        np.maximum.accumulate(milliseconds - positions) + positions, unit="ms", utc=True
    )
    return frame[list(TRANSACTION_COLUMNS)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert IEEE-CIS to the canonical schema")
    parser.add_argument("--input", default="data/raw/ieee")
    parser.add_argument("--out", default="raw/transactions_ieee.parquet")
    parser.add_argument("--nrows", type=int, default=None)
    args = parser.parse_args(argv)

    frame = to_canonical(load(args.input, args.nrows))
    path = write_parquet(frame, args.out)
    print(
        f"wrote {len(frame):,} transactions to {path} "
        f"(fraud rate {frame['is_fraud'].mean():.4%}); now run `make features`"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
