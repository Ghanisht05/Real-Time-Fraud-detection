"""Publish a live transaction stream to the bus.

    python -m simulator.producer --tps 500 --duration 60
    python -m simulator.producer --tps 200 --duration 300 --drift-after 120

``--drift-after`` switches the generator to the drifted fraud mix mid-run,
which is what the drift monitor is supposed to notice.
"""

from __future__ import annotations

import argparse
import time

from bus import get_bus
from core.config import get_settings
from core.logging_setup import get_logger
from simulator.generator import SimulatorConfig, TransactionSimulator

LOG = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stream synthetic transactions to the bus")
    parser.add_argument("--tps", type=float, default=200.0)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--drift-after", type=float, default=None)
    parser.add_argument("--topic", default=None)
    parser.add_argument("--backend", default=None, choices=("kafka", "memory"))
    parser.add_argument(
        "--fraud-rate",
        type=float,
        default=None,
        help="override the injected fraud rate; a 20-second demo clip at the "
        "real 0.7%% rate usually contains no fraud at all",
    )
    parser.add_argument("--config", default="configs/simulator.yaml")
    args = parser.parse_args(argv)

    settings = get_settings()
    topic = args.topic or settings.topic_transactions
    bus = get_bus(args.backend)
    config = SimulatorConfig.load(args.config)
    if args.fraud_rate is not None:
        config.raw["fraud"]["target_rate"] = args.fraud_rate
    simulator = TransactionSimulator(config)

    published = 0
    frauds = 0
    started = time.time()
    try:
        for txn in simulator.iter_live(
            tps=args.tps, duration_s=args.duration, drift_after_s=args.drift_after
        ):
            bus.publish(topic, key=txn.card_id, value=txn.model_dump(mode="json"))
            published += 1
            frauds += int(txn.is_fraud or 0)
            if published % 2000 == 0:
                bus.flush()
                LOG.info(
                    "producing",
                    published=published,
                    frauds=frauds,
                    tps=round(published / max(1e-6, time.time() - started), 1),
                )
    finally:
        bus.close()

    elapsed = time.time() - started
    LOG.info(
        "producer_finished",
        published=published,
        frauds=frauds,
        seconds=round(elapsed, 2),
        achieved_tps=round(published / max(1e-6, elapsed), 1),
    )
    print(
        f"published {published:,} transactions ({frauds:,} fraudulent) in {elapsed:.1f}s "
        f"= {published / max(1e-6, elapsed):,.0f} TPS to topic '{topic}'"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
