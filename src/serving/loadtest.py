"""Load test: drive the decision path at a target TPS and report the histogram.

    python -m serving.loadtest --tps 500 --duration 60          # in-process
    python -m serving.loadtest --tps 500 --url http://localhost:8080/decide

In-process mode measures the decision path itself (feature fetch, inference,
policy, reason codes).  HTTP mode adds uvicorn, JSON serialisation and the
network, which is the number the README quotes.  A `locustfile.py` is provided
for anyone who wants the Locust UI; this harness exists so the README number is
reproducible with one command and no extra service.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from core.config import get_settings
from core.logging_setup import get_logger
from data.duckdb_io import RAW_TRANSACTIONS, read_parquet
from serving.replay import alignment_shift, transactions_from_frame
from serving.runtime import DecisionService

LOG = get_logger(__name__)

PERCENTILES = (50, 90, 95, 99, 99.9)


def _summarise(
    latencies: list[float], stages: dict[str, list[float]], elapsed: float, target_tps: float
) -> dict[str, Any]:
    values = np.asarray(latencies, dtype=float)
    payload: dict[str, Any] = {
        "requests": len(latencies),
        "seconds": round(elapsed, 2),
        "target_tps": target_tps,
        "achieved_tps": round(len(latencies) / max(1e-9, elapsed), 1),
        "mean_ms": round(float(values.mean()), 3),
        "budget_ms": 50.0,
        "budget_met": bool(np.percentile(values, 99) < 50.0),
    }
    for percentile in PERCENTILES:
        payload[f"p{percentile}_ms"] = round(float(np.percentile(values, percentile)), 3)
    payload["max_ms"] = round(float(values.max()), 3)
    payload["stages"] = {
        name: {
            "mean_ms": round(statistics.fmean(series), 3),
            "p99_ms": round(float(np.percentile(series, 99)), 3),
        }
        for name, series in stages.items()
        if series
    }
    payload["histogram"] = _histogram(values)
    return payload


def _histogram(values: npt.NDArray[Any]) -> list[dict[str, Any]]:
    edges = [0, 1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50, 75, 100, 250, 1000]
    counts, _ = np.histogram(values, bins=edges)
    return [
        {
            "lower_ms": edges[index],
            "upper_ms": edges[index + 1],
            "count": int(count),
            "share": round(float(count) / max(1, len(values)), 5),
        }
        for index, count in enumerate(counts)
        if count
    ]


def run_in_process(
    tps: float, duration: float, warmup: int = 200, prime_days: int = 8, workers: int = 12
) -> dict[str, Any]:
    service = DecisionService.build()
    frame = read_parquet(RAW_TRANSACTIONS)
    timestamps = pd.to_datetime(frame["event_ts"], utc=True)
    # Priming dominates wall-clock, not the measurement.  Eight days fills every
    # short window and most of the long ones; what it cannot do is change the
    # *cost* of a read, which is O(1) in the window length by construction.
    recent = frame[timestamps >= timestamps.max() - pd.Timedelta(days=prime_days)]
    service.prime_from_frame(recent)

    # The replayed pool has to live on the same shifted clock as the priming,
    # or every request looks like a card that has been dormant for months.
    shift = alignment_shift(recent)
    pool = list(transactions_from_frame(recent.tail(40000), time_shift=shift))
    if not pool:  # pragma: no cover
        raise SystemExit("no transactions to replay")

    for txn in pool[:warmup]:  # JIT the model and fill caches
        service.decide(txn, update_store=False)

    latencies: list[float] = []
    stages: dict[str, list[float]] = {
        "feature_fetch": [],
        "inference": [],
        "policy": [],
        "reason_codes": [],
    }
    lock = threading.Lock()
    interval = 1.0 / max(tps, 1e-9)
    started = time.perf_counter()
    counter = itertools.count()

    def fire(txn: Any) -> None:
        request_start = time.perf_counter()
        record = service.decide(txn, update_store=False)
        elapsed_ms = (time.perf_counter() - request_start) * 1000.0
        latency = record.decision.latency
        with lock:
            latencies.append(elapsed_ms)
            stages["feature_fetch"].append(latency.feature_fetch_ms)
            stages["inference"].append(latency.inference_ms)
            stages["policy"].append(latency.policy_ms)
            stages["reason_codes"].append(latency.reason_codes_ms)

    # Concurrency is what lets a single box actually offer 500 TPS: one
    # request costs a few milliseconds, so a serial driver tops out around
    # 1/latency.  NumPy, LightGBM and the Redis client all release the GIL.
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = []
        while time.perf_counter() - started < duration:
            index = next(counter)
            futures.append(executor.submit(fire, pool[index % len(pool)]))
            sleep_for = (started + (index + 1) * interval) - time.perf_counter()
            if sleep_for > 0:
                time.sleep(sleep_for)
        for future in futures:
            future.result()

    elapsed = time.perf_counter() - started
    payload = _summarise(latencies, stages, elapsed, tps)
    payload["mode"] = "in_process" if workers == 1 else f"in_process_w{workers}"
    payload["workers"] = workers
    return payload


def run_http(url: str, tps: float, duration: float, workers: int = 16) -> dict[str, Any]:
    import httpx

    frame = read_parquet(RAW_TRANSACTIONS)
    timestamps = pd.to_datetime(frame["event_ts"], utc=True)
    pool = [
        json.loads(txn.model_dump_json())
        for txn in transactions_from_frame(
            frame[timestamps >= timestamps.max() - pd.Timedelta(days=2)].tail(20000)
        )
    ]
    latencies: list[float] = []
    client = httpx.Client(timeout=10.0)

    def fire(payload: dict[str, Any]) -> float:
        start = time.perf_counter()
        response = client.post(url, json=payload)
        response.raise_for_status()
        return (time.perf_counter() - start) * 1000.0

    interval = 1.0 / max(tps, 1e-9)
    started = time.perf_counter()
    index = 0
    with ThreadPoolExecutor(max_workers=workers) as pool_executor:
        futures = []
        while time.perf_counter() - started < duration:
            futures.append(pool_executor.submit(fire, pool[index % len(pool)]))
            index += 1
            sleep_for = (started + index * interval) - time.perf_counter()
            if sleep_for > 0:
                time.sleep(sleep_for)
        for future in futures:
            try:
                latencies.append(future.result())
            except Exception as error:  # pragma: no cover
                LOG.warning("request_failed", error=str(error))
    client.close()

    payload = _summarise(latencies, {}, time.perf_counter() - started, tps)
    payload["mode"] = "http"
    payload["url"] = url
    return payload


def write_report(payload: dict[str, Any]) -> None:
    reports = get_settings().reports_path
    reports.mkdir(parents=True, exist_ok=True)
    suffix = payload["mode"]
    (reports / f"latency_{suffix}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"# Latency ({payload['mode']}, {payload['achieved_tps']:,.0f} TPS achieved)",
        "",
        f"{payload['requests']:,} requests over {payload['seconds']}s. "
        f"Budget: p99 < {payload['budget_ms']}ms -> "
        f"**{'MET' if payload['budget_met'] else 'MISSED'}**",
        "",
        "| percentile | latency (ms) |",
        "|---|---:|",
    ]
    for percentile in PERCENTILES:
        lines.append(f"| p{percentile} | {payload[f'p{percentile}_ms']:.2f} |")
    lines.append(f"| max | {payload['max_ms']:.2f} |")

    if payload.get("stages"):
        lines += [
            "",
            "## Where the time goes",
            "",
            "| stage | mean (ms) | p99 (ms) |",
            "|---|---:|---:|",
        ]
        for name, stage in payload["stages"].items():
            lines.append(f"| {name} | {stage['mean_ms']:.3f} | {stage['p99_ms']:.3f} |")

    lines += ["", "## Histogram", "", "| bucket (ms) | count | share |", "|---|---:|---:|"]
    for bucket in payload["histogram"]:
        lines.append(
            f"| {bucket['lower_ms']}-{bucket['upper_ms']} | {bucket['count']:,} | {bucket['share']:.2%} |"
        )
    (reports / f"latency_{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load test the decision path")
    parser.add_argument("--tps", type=float, default=500.0)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--url", default=None, help="hit a running service instead of in-process")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--prime-days", type=int, default=8)
    args = parser.parse_args(argv)

    payload = (
        run_http(args.url, args.tps, args.duration, args.workers)
        if args.url
        else run_in_process(
            args.tps, args.duration, prime_days=args.prime_days, workers=args.workers
        )
    )
    write_report(payload)

    print(
        f"\n{payload['mode']}: {payload['requests']:,} requests, "
        f"{payload['achieved_tps']:,.0f} TPS achieved (target {payload['target_tps']:,.0f})"
    )
    for percentile in PERCENTILES:
        print(f"  p{percentile:<5} {payload[f'p{percentile}_ms']:>8.2f} ms")
    print(f"  max    {payload['max_ms']:>8.2f} ms")
    if payload.get("stages"):
        print("\n  stage breakdown (mean / p99 ms):")
        for name, stage in payload["stages"].items():
            print(f"    {name:<14}{stage['mean_ms']:>8.3f} {stage['p99_ms']:>8.3f}")
    print(f"\n  p99 < 50ms budget: {'MET' if payload['budget_met'] else 'MISSED'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
