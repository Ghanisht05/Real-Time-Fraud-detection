"""`make report`: assemble every generated number into reports/RESULTS.md.

Nothing here computes a metric.  It reads the JSON/CSV that the pipeline
scripts wrote and formats it, so the README can point at a file that is
provably a function of the code rather than of the author's memory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from core.config import ARTIFACT_DIR, get_settings
from core.logging_setup import get_logger

LOG = get_logger(__name__)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def build() -> Path:
    settings = get_settings()
    reports = settings.reports_path
    reports.mkdir(parents=True, exist_ok=True)

    training = _load_json(reports / "training_report.json")
    thresholds = _load_json(ARTIFACT_DIR / "thresholds.json")
    threshold_report = _load_json(ARTIFACT_DIR / "threshold_report.json")
    drift = _load_json(reports / "drift_report.json")
    latency = _load_json(reports / "latency_in_process.json")
    latency_http = _load_json(reports / "latency_http.json")
    hybrid = _load_csv(reports / "hybrid_lift.csv")
    split = _load_json(ARTIFACT_DIR / "split.json")

    lines: list[str] = [
        "# Results",
        "",
        "Every number on this page is written by a script in this repository. "
        "Regenerate the lot with `make all && make loadtest && make drift && make backtest`.",
        "",
    ]

    if split:
        lines += [
            "## Dataset and split",
            "",
            "| window | rows | frauds | fraud rate | from | to |",
            "|---|---:|---:|---:|---|---|",
        ]
        for name, window in split["windows"].items():
            lines.append(
                f"| {name} | {window['rows']:,} | {window['fraud']:,} | "
                f"{window['fraud_rate']:.4%} | {window['start'][:10]} | {window['end'][:10]} |"
            )
        overlap = split.get("entity_overlap", {})
        lines += [
            "",
            "Entity overlap between train and test: "
            + ", ".join(f"`{key}` {value:.1%}" for key, value in overlap.items())
            + ". This is why a card-grouped run is reported alongside the out-of-time one.",
            "",
        ]

    if training:
        lines += [
            "## Model performance (test window, scored once)",
            "",
            "| model | PR-AUC | ROC-AUC | recall @1% review | recall @0.1% decline | "
            "value detection @1% | alerts per fraud |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, payload in training["models"].items():
            test = payload["test"]
            lines.append(
                f"| {name} | {test['pr_auc']:.4f} | {test['roc_auc']:.4f} | "
                f"{test['recall@review_1pct']:.4f} | {test['recall@decline_0.1pct']:.4f} | "
                f"{test['vdr@review_1pct']:.4f} | {test['alert_to_fraud@review_1pct']:.1f} |"
            )
        probe = training.get("entity_leakage_probe", {})
        if probe:
            lines += [
                "",
                f"Card-grouped split (no card appears in two windows): PR-AUC "
                f"**{probe['pr_auc']:.4f}**. The gap against the out-of-time number is the "
                "size of the entity-memorisation effect.",
                "",
            ]
        if training.get("top_features"):
            lines += ["### Top features by gain", "", "| feature | gain |", "|---|---:|"]
            for entry in training["top_features"][:15]:
                lines.append(f"| {entry['feature']} | {entry['gain']:,.0f} |")
            lines.append("")

    if thresholds:
        lines += [
            "## Operating point (cost-optimised, fitted on validation)",
            "",
            "| amount band | review threshold | decline threshold | review rate | decline rate | rows |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, band in thresholds["bands"].items():
            lines.append(
                f"| {name} | {band['review_threshold']:.3f} | {band['decline_threshold']:.3f} | "
                f"{band['review_rate']:.4f} | {band['decline_rate']:.4f} | {band['rows']:,} |"
            )
        lines += ["", "![threshold sweep](threshold_sweep.png)", ""]

    if not hybrid.empty:
        lines += [
            "## Rules vs model vs hybrid (test window)",
            "",
            hybrid.to_markdown(index=False, floatfmt=".4f"),
            "",
        ]

    if latency:
        lines += [
            f"## Latency ({latency['mode']}, {latency['achieved_tps']:,.0f} TPS)",
            "",
            "| percentile | ms |",
            "|---|---:|",
        ]
        for percentile in (50, 90, 95, 99, 99.9):
            lines.append(f"| p{percentile} | {latency[f'p{percentile}_ms']:.2f} |")
        lines += [
            "",
            f"Budget p99 < 50ms: **{'MET' if latency['budget_met'] else 'MISSED'}**",
            "",
        ]
        if latency.get("stages"):
            lines += ["| stage | mean ms | p99 ms |", "|---|---:|---:|"]
            for name, stage in latency["stages"].items():
                lines.append(f"| {name} | {stage['mean_ms']:.3f} | {stage['p99_ms']:.3f} |")
            lines.append("")
    if latency_http:
        lines += [
            f"HTTP path (uvicorn + JSON + loopback, {latency_http['achieved_tps']:,.0f} TPS): "
            f"p50 {latency_http['p50_ms']:.2f}ms, p99 {latency_http['p99_ms']:.2f}ms, "
            f"budget **{'MET' if latency_http['budget_met'] else 'MISSED'}**.",
            "",
        ]

    if drift:
        lines += [
            "## Drift detection",
            "",
            f"Fraud mix shifted at `{drift['drift_injected_at']}`; PSI alert raised at "
            f"`{drift['detected_at']}` = **{drift['minutes_to_detect']} minutes** of stream time "
            f"(threshold PSI > {drift['alert_threshold']}).",
            "",
        ]
        psi_frame = pd.DataFrame(drift.get("psi_before_vs_after", [])).head(8)
        if not psi_frame.empty:
            lines += [psi_frame.to_markdown(index=False, floatfmt=".4f"), ""]

    backtests = sorted(reports.glob("backtest_*.json"))
    if backtests:
        lines += ["## Policy backtests", ""]
        for path in backtests:
            payload = _load_json(path)
            delta = payload["delta"]
            lines.append(
                f"- **{payload['candidate']['name']}** vs {payload['incumbent']['name']}: "
                f"{delta['decisions_changed']:,} decisions changed, "
                f"{delta['additional_fraud_caught']:+,} fraud caught "
                f"(Rs.{delta['additional_fraud_value_caught']:,.0f}), "
                f"{delta['additional_false_declines']:+,} false declines, "
                f"net Rs.{delta['expected_annual_value_delta']:,.0f}/yr -> "
                f"**{payload['recommendation']}**"
            )
        lines.append("")

    if threshold_report:
        lines += [
            f"Threshold fit covered {threshold_report['test_rows']:,} test transactions "
            f"({threshold_report['test_frauds']:,} frauds).",
            "",
        ]

    path = reports / "RESULTS.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOG.info("results_written", path=str(path))
    return path


def main(argv: list[str] | None = None) -> int:
    path = build()
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
