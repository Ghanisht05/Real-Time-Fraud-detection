"""Bus consumer: score everything on the transactions topic, publish decisions.

    python -m serving.consumer --max 10000

This is the streaming half of the system; the FastAPI service is the synchronous
half.  Both share one :class:`DecisionService`, so they cannot drift apart.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from bus import get_bus
from core.config import get_settings
from core.logging_setup import get_logger
from core.schema import Transaction
from data.duckdb_io import DECISION_LOG, RAW_TRANSACTIONS, read_parquet, write_parquet
from serving.runtime import DecisionService

LOG = get_logger(__name__)


def prime_service(service: DecisionService, days: int = 8) -> int:
    """Load recent history into the online store so windows are not empty."""
    try:
        frame = read_parquet(RAW_TRANSACTIONS)
    except FileNotFoundError:
        LOG.warning("no_history_to_prime")
        return 0
    timestamps = pd.to_datetime(frame["event_ts"], utc=True)
    recent = frame[timestamps >= timestamps.max() - pd.Timedelta(days=days)]
    return service.prime_from_frame(recent)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score the transaction stream")
    parser.add_argument(
        "--max", type=int, default=0, help="stop after N transactions (0 = unlimited)"
    )
    parser.add_argument("--timeout", type=float, default=5.0, help="idle seconds before exiting")
    parser.add_argument("--no-prime", action="store_true")
    parser.add_argument("--out", default=DECISION_LOG)
    args = parser.parse_args(argv)

    settings = get_settings()
    service = DecisionService.build()
    if not args.no_prime:
        prime_service(service)

    bus = get_bus()
    rows: list[dict[str, Any]] = []
    started = time.time()
    idle_since = time.time()

    while True:
        drained = 0
        for payload in bus.consume(settings.topic_transactions, group="scorer", timeout=1.0):
            txn = Transaction(**payload)
            record = service.decide(txn)
            bus.publish(
                settings.topic_decisions,
                key=txn.card_id,
                value=json.loads(record.decision.model_dump_json()),
            )
            rows.append(record.as_row())
            drained += 1
            if args.max and len(rows) >= args.max:
                break
        if drained:
            idle_since = time.time()
        if (args.max and len(rows) >= args.max) or (time.time() - idle_since) > args.timeout:
            break

    bus.close()
    elapsed = time.time() - started
    if rows:
        frame = pd.DataFrame(rows)
        path = write_parquet(frame, args.out)
        counts = frame["decision"].value_counts().to_dict()
        LOG.info(
            "consumer_finished",
            scored=len(rows),
            seconds=round(elapsed, 2),
            decisions=counts,
            p99_latency_ms=round(float(frame["latency_ms"].quantile(0.99)), 2),
            path=str(path),
        )
        print(
            f"scored {len(rows):,} transactions in {elapsed:.1f}s -> {counts}; "
            f"p50={frame['latency_ms'].median():.2f}ms p99={frame['latency_ms'].quantile(0.99):.2f}ms"
        )
        print(f"decision log -> {Path(path)}")
    else:
        print("no transactions on the topic - run `python -m simulator.producer` first")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
