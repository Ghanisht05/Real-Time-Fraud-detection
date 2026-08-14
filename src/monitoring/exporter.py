"""Push offline-computed monitoring numbers into Prometheus gauges.

The API exports live metrics itself; this exists so that batch artefacts (the
drift report, the champion/challenger comparison) also show up on the same
Grafana board instead of living only in a JSON file nobody opens.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from core.config import get_settings
from core.logging_setup import get_logger
from data.duckdb_io import DECISION_LOG, data_path
from serving import metrics

LOG = get_logger(__name__)


def export_drift(path: Path | None = None) -> dict[str, float]:
    settings = get_settings()
    source = path or settings.reports_path / "drift_report.json"
    if not source.exists():
        return {}
    payload = json.loads(source.read_text(encoding="utf-8"))
    values: dict[str, float] = {}
    for entry in payload.get("psi_before_vs_after", []):
        metrics.PSI_GAUGE.labels(target=entry["feature"]).set(float(entry["psi"]))
        values[entry["feature"]] = float(entry["psi"])
        if entry["status"] == "alert":
            metrics.DRIFT_ALERTS.labels(target=entry["feature"]).inc()
    return values


def champion_challenger_report() -> dict[str, Any]:
    """Compare champion and challenger on the same logged live traffic."""
    settings = get_settings()
    path = Path(data_path(DECISION_LOG))
    if not path.exists():
        return {}
    frame = pd.read_parquet(path)
    shadow = frame.dropna(subset=["shadow_risk_score"])
    if shadow.empty:
        return {}

    delta = shadow["risk_score"] - shadow["shadow_risk_score"]
    payload: dict[str, Any] = {
        "transactions": len(shadow),
        "champion_mean_score": float(shadow["risk_score"].mean()),
        "challenger_mean_score": float(shadow["shadow_risk_score"].mean()),
        "mean_delta": float(delta.mean()),
        "p99_abs_delta": float(delta.abs().quantile(0.99)),
        "rank_correlation": float(
            shadow["risk_score"].corr(shadow["shadow_risk_score"], method="spearman")
        ),
    }
    if "is_fraud" in shadow.columns and shadow["is_fraud"].notna().any():
        labelled = shadow.dropna(subset=["is_fraud"])
        if labelled["is_fraud"].nunique() > 1:
            from sklearn.metrics import average_precision_score

            payload["champion_pr_auc"] = float(
                average_precision_score(labelled["is_fraud"], labelled["risk_score"])
            )
            payload["challenger_pr_auc"] = float(
                average_precision_score(labelled["is_fraud"], labelled["shadow_risk_score"])
            )
            payload["verdict"] = (
                "keep champion"
                if payload["champion_pr_auc"] >= payload["challenger_pr_auc"]
                else "challenger is ahead - backtest a promotion"
            )

    reports = settings.reports_path
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "champion_challenger.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (reports / "champion_challenger.md").write_text(
        "# Champion vs challenger (shadow mode, live traffic)\n\n"
        + "\n".join(f"- **{key}**: {value}" for key, value in payload.items())
        + "\n\nThe challenger scored every one of these transactions and decided none of them.\n",
        encoding="utf-8",
    )
    LOG.info("champion_challenger_report", **payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export batch monitoring artefacts")
    parser.add_argument("--drift", action="store_true")
    parser.add_argument("--champion-challenger", action="store_true")
    args = parser.parse_args(argv)

    if args.drift or not args.champion_challenger:
        values = export_drift()
        print(f"exported {len(values)} PSI gauges")
    if args.champion_challenger or not args.drift:
        payload = champion_challenger_report()
        if payload:
            for key, value in payload.items():
                print(f"  {key}: {value}")
        else:
            print("no shadow scores logged yet - run `make demo` first")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
