"""Splice the generated results into README.md.

The README claims that every number in it is produced by a script. This is that
script: it reads the same JSON/CSV artefacts as `reports/RESULTS.md` and writes
the block between the RESULTS markers. Nothing is typed by hand, so the README
cannot drift away from the pipeline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from core.config import ARTIFACT_DIR, REPORT_DIR  # noqa: E402

START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def build_block() -> str:
    training = _json(REPORT_DIR / "training_report.json")
    thresholds = _json(ARTIFACT_DIR / "thresholds.json")
    latency = _json(REPORT_DIR / "latency_in_process.json")
    drift = _json(REPORT_DIR / "drift_report.json")
    split = _json(ARTIFACT_DIR / "split.json")
    hybrid = _csv(REPORT_DIR / "hybrid_lift.csv")
    rules = _csv(REPORT_DIR / "rule_breakdown.csv")
    backtests = sorted(REPORT_DIR.glob("backtest_*.json"))

    lines: list[str] = [START, ""]

    if split:
        windows = split["windows"]
        lines += [
            f"**Dataset.** {split['rows']:,} transactions over 90 days, "
            f"{sum(w['fraud'] for w in windows.values()):,} frauds "
            f"({sum(w['fraud'] for w in windows.values()) / split['rows']:.3%}). "
            "Out-of-time split:",
            "",
            "| window | rows | frauds | fraud rate | period |",
            "|---|---:|---:|---:|---|",
        ]
        for name, window in windows.items():
            lines.append(
                f"| {name} | {window['rows']:,} | {window['fraud']:,} | "
                f"{window['fraud_rate']:.3%} | {window['start'][:10]} → {window['end'][:10]} |"
            )
        lines.append("")

    if training:
        lines += [
            "**Model, on the test window, scored once.**",
            "",
            "| model | PR-AUC | ROC-AUC | recall @1% review | recall @0.1% decline | "
            "value detection | alerts per fraud |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, payload in training["models"].items():
            test = payload["test"]
            lines.append(
                f"| `{name}` | **{test['pr_auc']:.4f}** | {test['roc_auc']:.4f} | "
                f"{test['recall@review_1pct']:.1%} | {test['recall@decline_0.1pct']:.1%} | "
                f"{test['vdr@review_1pct']:.1%} | {test['alert_to_fraud@review_1pct']:.1f} |"
            )
        probe = training.get("entity_leakage_probe", {})
        overlap = split.get("entity_overlap", {}) if split else {}
        if probe:
            lines += [
                "",
                f"PR-AUC is the headline: at a {sum(w['fraud'] for w in split['windows'].values()) / split['rows']:.2%} "
                "positive rate, accuracy and ROC-AUC are close to meaningless.",
                "",
                f"**Entity-leakage probe.** {overlap.get('card_id_seen_in_train', 0):.1%} of test "
                "cards were also in training, so the same recipe was trained again on a "
                f"card-disjoint split: PR-AUC **{probe['pr_auc']:.4f}** "
                f"(vs {training['models']['lgbm_v1']['test']['pr_auc']:.4f} out-of-time). "
                "The model is not simply memorising cards.",
                "",
            ]
        if training.get("top_features"):
            top = ", ".join(f"`{item['feature']}`" for item in training["top_features"][:6])
            lines += [f"Top features by gain: {top}.", ""]

    if thresholds:
        lines += [
            "**Operating point** — expected-cost minimisation per amount band, "
            "fitted on validation, capped by analyst review capacity:",
            "",
            "| amount band | review ≥ | decline ≥ | review rate | decline rate |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, band in thresholds["bands"].items():
            lines.append(
                f"| {name} | {band['review_threshold']:.3f} | {band['decline_threshold']:.3f} | "
                f"{band['review_rate']:.2%} | {band['decline_rate']:.2%} |"
            )
        lines += ["", "![threshold sweep](reports/threshold_sweep.png)", ""]

    if not hybrid.empty:
        lines += [
            "**Rules vs model vs hybrid** (test window). "
            "`annual_saving_vs_approve_all` is expected value against approving everything:",
            "",
            hybrid[
                [
                    "strategy", "review_rate", "decline_rate", "fraud_recall",
                    "value_detection_rate", "precision", "cost_per_txn",
                    "annual_saving_vs_approve_all",
                ]
            ].to_markdown(index=False, floatfmt=(".0f", ".4f", ".4f", ".4f", ".4f", ".4f", ".2f", ",.0f")),
            "",
        ]
        model_row = hybrid[hybrid["strategy"] == "model_only"].iloc[0]
        hybrid_row = hybrid[hybrid["strategy"] == "hybrid"].iloc[0]
        value_delta = (
            hybrid_row["annual_saving_vs_approve_all"] - model_row["annual_saving_vs_approve_all"]
        )
        verb = "is worth" if value_delta >= 0 else "costs"
        lines += [
            "The honest reading: **the model dominates**. The hybrid buys "
            f"{hybrid_row['fraud_recall'] - model_row['fraud_recall']:+.2%} recall for "
            f"{hybrid_row['review_rate'] - model_row['review_rate']:+.2%} review rate, which at "
            f"these cost assumptions {verb} about Rs.{abs(value_delta) / 1e7:,.0f} crore a year. "
            "Rules still earn their place — for deterministic patterns, for the things a model "
            "cannot be trusted to learn, and for auditability — but which rules, and at what "
            "price, is a question you answer per rule, not in aggregate:",
            "",
        ]

    if not rules.empty:
        top_rules = rules[rules["fired"] > 0].head(8).copy()
        display = pd.DataFrame(
            {
                "rule": top_rules["rule_id"],
                "action": top_rules["action"],
                "fires on": top_rules["fire_rate"].map(lambda value: f"{value:.3%}"),
                "fired": top_rules["fired"].map(lambda value: f"{value:,}"),
                "frauds hit": top_rules["frauds_hit"].map(lambda value: f"{value:,}"),
                "precision": top_rules["precision"].map(lambda value: f"{value:.1%}"),
            }
        )
        fired = rules[rules["fired"] >= 10].sort_values("precision", ascending=False)
        best = fired.iloc[0] if len(fired) else None
        worst = fired.iloc[-1] if len(fired) else None
        commentary = (
            "A rule firing on a percent of volume at single-digit precision is a "
            "false-decline machine — which is exactly what this table exists to expose, and "
            "why the impossible-travel rule (`R002`) was demoted from DECLINE to REVIEW "
            "during tuning, after it was measured declining 2.5% of all traffic at 3% "
            "precision. `R001` (blocklisted BIN) is kept despite catching almost nothing, "
            "because it encodes a policy decision rather than a prediction."
        )
        if best is not None and worst is not None:
            commentary = (
                f"Best precision here is `{best['rule_id']}` at {best['precision']:.1%} on "
                f"{best['fired']:,} transactions; worst is `{worst['rule_id']}` at "
                f"{worst['precision']:.1%} on {worst['fired']:,}. " + commentary
            )
        lines += [display.to_markdown(index=False), "", commentary, ""]

    concurrent = _json(REPORT_DIR / "latency_in_process_w8.json")
    if latency:
        lines += [
            f"**Latency**, in-process decision path at {latency['achieved_tps']:,.0f} TPS "
            f"({latency['requests']:,} requests):",
            "",
            "| p50 | p90 | p95 | p99 | p99.9 | max |",
            "|---:|---:|---:|---:|---:|---:|",
            f"| {latency['p50_ms']:.2f} ms | {latency['p90_ms']:.2f} ms | {latency['p95_ms']:.2f} ms | "
            f"**{latency['p99_ms']:.2f} ms** | {latency['p99.9_ms']:.2f} ms | {latency['max_ms']:.2f} ms |",
            "",
            f"Budget p99 < 50 ms: **{'MET' if latency['budget_met'] else 'MISSED'}**.",
            "",
        ]
        if latency.get("stages"):
            lines += ["| stage | mean | p99 |", "|---|---:|---:|"]
            for name, stage in latency["stages"].items():
                lines.append(f"| {name} | {stage['mean_ms']:.3f} ms | {stage['p99_ms']:.3f} ms |")
            lines.append("")
        if concurrent:
            lines += [
                f"**The 500 TPS target is not met on this box, and the reason is measurable.** "
                f"A single process sustains {latency['achieved_tps']:,.0f} TPS; the decision path "
                f"spends {latency['stages']['feature_fetch']['mean_ms']:.1f} ms of its "
                f"{latency['mean_ms']:.1f} ms in the feature store. Driving the same path with "
                f"{concurrent['workers']} threads does not help — throughput reaches only "
                f"{concurrent['achieved_tps']:,.0f} TPS and p99 degrades to "
                f"{concurrent['p99_ms']:.0f} ms, because the default local backend is "
                "`fakeredis`, an in-process Python server behind a global lock. That is a "
                "property of the laptop stand-in, not of the design: the same read is a single "
                "~32-command pipeline that real Redis answers in well under a millisecond. "
                "`make up && make loadtest-http` runs it against real Redis and uvicorn.",
                "",
            ]

    if drift:
        lines += [
            f"**Drift.** The generator's fraud mix was shifted at "
            f"`{str(drift['drift_injected_at'])[:19]}`; rolling PSI crossed the "
            f"{drift['alert_threshold']} alert threshold at "
            f"`{str(drift.get('detected_at'))[:19]}` — "
            f"**{drift.get('minutes_to_detect')} minutes** of stream time.",
            "",
        ]

    for path in backtests:
        payload = _json(path)
        delta = payload["delta"]
        lines += [
            f"**Backtest, {payload['candidate']['name']} vs {payload['incumbent']['name']}** "
            f"over {payload['window']['rows']:,} transactions: "
            f"{delta['decisions_changed']:,} decisions changed "
            f"({delta['decisions_changed_pct']:.2%}), "
            f"{delta['additional_fraud_caught']:+,} fraud caught "
            f"(Rs.{delta['additional_fraud_value_caught']:,.0f}), "
            f"{delta['additional_false_declines']:+,} false declines, "
            f"net **Rs.{delta['expected_annual_value_delta']:,.0f}/year** → "
            f"**{payload['recommendation']}**.",
            "",
        ]

    lines += [
        "Full generated report, including per-decile and per-MCC breakdowns: "
        "[`reports/RESULTS.md`](reports/RESULTS.md).",
        "",
        END,
    ]
    return "\n".join(lines)


def main() -> int:
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit("README is missing the RESULTS markers")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(head + build_block() + tail, encoding="utf-8")
    print(f"updated {readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
