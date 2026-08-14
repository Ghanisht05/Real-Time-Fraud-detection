"""CLI: materialise the historical transaction table.

python -m data.generate_history --days 90
"""

from __future__ import annotations

import argparse

from core.logging_setup import get_logger
from data.duckdb_io import RAW_TRANSACTIONS, write_parquet
from simulator.generator import SimulatorConfig, TransactionSimulator

LOG = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the synthetic transaction history")
    parser.add_argument("--days", type=int, default=None, help="override configs/simulator.yaml")
    parser.add_argument("--out", type=str, default=RAW_TRANSACTIONS)
    parser.add_argument(
        "--drift-after-day",
        type=int,
        default=None,
        help="switch to the drifted fraud mix after this day index",
    )
    parser.add_argument("--config", type=str, default="configs/simulator.yaml")
    args = parser.parse_args(argv)

    simulator = TransactionSimulator(SimulatorConfig.load(args.config))
    frame = simulator.generate_history(days=args.days, drift_after_day=args.drift_after_day)
    path = write_parquet(frame, args.out)

    fraud_by_type = (
        frame[frame["is_fraud"] == 1]["fraud_type"].value_counts().to_dict()
        if int(frame["is_fraud"].sum())
        else {}
    )
    LOG.info(
        "history_written",
        path=str(path),
        rows=len(frame),
        fraud_rate=round(float(frame["is_fraud"].mean()), 5),
        by_typology=fraud_by_type,
        first_ts=str(frame["event_ts"].min()),
        last_ts=str(frame["event_ts"].max()),
    )
    print(
        f"wrote {len(frame):,} transactions to {path} "
        f"(fraud rate {frame['is_fraud'].mean():.4%}, typologies: {fraud_by_type})"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
