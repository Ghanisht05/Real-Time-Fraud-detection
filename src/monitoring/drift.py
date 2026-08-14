"""`make drift`: fit the PSI baseline, then prove the monitor catches injected drift.

Two modes:

  --fit      freeze the training-window distribution into artifacts/drift_baseline.json
  --simulate generate a second dataset whose fraud mix shifts mid-run, feed it
             through the monitor in time order, and report how long it took to
             raise the alert
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd

from core.config import ARTIFACT_DIR, get_settings
from core.logging_setup import get_logger
from features.definitions import get_registry
from features.offline import OfflineMaterialiser
from features.target_encoding import TargetEncodingTable
from monitoring.psi import DEFAULT_ALERT_THRESHOLD, DriftMonitor, psi_report
from simulator.generator import SimulatorConfig, TransactionSimulator
from training.build_features import load_features
from training.model_io import ModelArtifact
from training.splits import out_of_time_split

LOG = get_logger(__name__)

# Monitoring every feature is noise; these are the ones a fraud typology shift
# actually moves, plus the score itself.
MONITORED = [
    "amount",
    "amount_log",
    "card_txn_count_1h",
    "card_txn_count_24h",
    "card_amount_sum_24h",
    "card_amount_zscore_30d",
    "card_distinct_merchant_30d",
    "device_distinct_card_30d",
    "card_implied_kmh_since_last_txn",
    "is_cross_border",
    "is_high_risk_mcc",
    "graph_component_fraud_rate",
    "te_merchant_id",
    "hour_sin",
]


def fit_baseline() -> dict[str, Any]:
    settings = get_settings()
    frame, _ = load_features()
    frame = frame.sort_values("ts_ms", kind="stable").reset_index(drop=True)
    split = out_of_time_split(frame)
    train = frame[split.train]

    champion = ModelArtifact.load("lgbm_v1", settings.models_path)
    scores = champion.predict(
        np.nan_to_num(champion.matrix(train), nan=0.0, posinf=0.0, neginf=0.0)
    )
    monitor = DriftMonitor.fit(train, MONITORED, scores)
    path = monitor.save()
    LOG.info("drift_baseline_saved", path=str(path), monitored=len(monitor.baselines))
    return {"path": str(path), "monitored": list(monitor.baselines)}


def simulate_drift(days: int = 20, drift_after_day: int = 10, batch: int = 500) -> dict[str, Any]:
    """Generate a stream whose fraud mix shifts, and time the detection."""
    settings = get_settings()
    registry = get_registry()
    monitor = DriftMonitor.load()
    champion = ModelArtifact.load("lgbm_v1", settings.models_path)

    simulator = TransactionSimulator(SimulatorConfig.load())
    drifted = simulator.generate_history(days=days, drift_after_day=drift_after_day)

    te_path = ARTIFACT_DIR / "target_encoding.json"
    table = TargetEncodingTable.load(te_path) if te_path.exists() else None
    features = OfflineMaterialiser(registry).materialise(drifted, target_encoding=table)
    features = features.sort_values("ts_ms", kind="stable").reset_index(drop=True)

    scores = champion.predict(
        np.nan_to_num(champion.matrix(features), nan=0.0, posinf=0.0, neginf=0.0)
    )

    drift_start_ms = int(
        (
            pd.to_datetime(features["event_ts"], utc=True).min()
            + pd.Timedelta(days=drift_after_day)
        ).timestamp()
        * 1000
    )
    monitored_columns = [name for name in monitor.baselines if name != "risk_score"]
    values: list[dict[str, float]] = [
        {str(key): float(value) for key, value in row.items()}
        for row in features[monitored_columns].to_dict(orient="records")
    ]

    timeline: list[dict[str, Any]] = []
    detected_at: int | None = None
    for index, row in enumerate(values):
        monitor.observe(row, float(scores[index]))
        if index % batch == 0 and index >= monitor.min_samples:
            alerts = monitor.alerts()
            timestamp = int(features["ts_ms"].iloc[index])
            timeline.append(
                {
                    "row": index,
                    "ts": str(features["event_ts"].iloc[index]),
                    "minutes_since_drift": round((timestamp - drift_start_ms) / 60000.0, 1),
                    "alerts": alerts,
                    "psi": monitor.compute(),
                }
            )
            if alerts and timestamp >= drift_start_ms and detected_at is None:
                detected_at = timestamp

    before = features[features["ts_ms"] < drift_start_ms]
    after = features[features["ts_ms"] >= drift_start_ms]
    table_report = psi_report(before, after, monitored_columns)

    payload = {
        "days": days,
        "drift_after_day": drift_after_day,
        "alert_threshold": DEFAULT_ALERT_THRESHOLD,
        "drift_injected_at": str(pd.to_datetime(drift_start_ms, unit="ms", utc=True)),
        "detected_at": str(pd.to_datetime(detected_at, unit="ms", utc=True))
        if detected_at
        else None,
        "minutes_to_detect": round((detected_at - drift_start_ms) / 60000.0, 1)
        if detected_at
        else None,
        "transactions_to_detect": next(
            (
                entry["row"]
                for entry in timeline
                if entry["alerts"] and entry["minutes_since_drift"] >= 0
            ),
            None,
        ),
        "psi_before_vs_after": table_report.to_dict(orient="records"),
        "final_psi": monitor.compute(),
    }

    reports = settings.reports_path
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "drift_report.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    table_report.to_csv(reports / "drift_psi.csv", index=False)
    (reports / "drift_report.md").write_text(
        "# Drift detection\n\n"
        f"Fraud mix shifted at day {drift_after_day} of {days} "
        f"({payload['drift_injected_at']}).\n\n"
        f"- alert threshold: PSI > {DEFAULT_ALERT_THRESHOLD}\n"
        f"- detected: {payload['detected_at'] or 'NOT DETECTED'}\n"
        f"- time to detect: {payload['minutes_to_detect']} minutes of stream time\n\n"
        "## PSI, pre-drift window vs post-drift window\n\n"
        + table_report.to_markdown(index=False, floatfmt=".4f")
        + "\n",
        encoding="utf-8",
    )
    LOG.info(
        "drift_simulated", **{key: payload[key] for key in ("detected_at", "minutes_to_detect")}
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PSI drift monitoring")
    parser.add_argument("--fit", action="store_true", help="freeze the training baseline")
    parser.add_argument("--simulate", action="store_true", help="inject drift and time detection")
    parser.add_argument("--days", type=int, default=20)
    parser.add_argument("--drift-after-day", type=int, default=10)
    args = parser.parse_args(argv)

    if args.fit or not args.simulate:
        payload = fit_baseline()
        print(f"drift baseline -> {payload['path']} ({len(payload['monitored'])} targets)")
    if args.simulate:
        payload = simulate_drift(args.days, args.drift_after_day)
        print(f"\ndrift injected at {payload['drift_injected_at']}")
        print(f"detected at       {payload['detected_at']}")
        print(f"time to detect    {payload['minutes_to_detect']} minutes of stream time")
        print("\ntop PSI movers:")
        table = pd.DataFrame(payload["psi_before_vs_after"]).head(8)
        print(table.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
