"""Counterfactual backtest: "should we ship this policy change?"

    make backtest POLICY=configs/policy_v2.yaml

Replays the last N days of stored transactions through both the incumbent and
the candidate policy and reports what actually changes:

  * a decision transition matrix (who moves from APPROVE to REVIEW, etc.)
  * additional fraud caught, in count and in rupees
  * additional false declines
  * net expected-value delta, annualised

Replay uses the stored feature table, so the candidate policy sees exactly the
feature values the live system saw at the time -- no recomputation with
hindsight.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from core.config import CostConfig, get_settings, resolve_path
from core.logging_setup import get_logger
from core.schema import DecisionType
from policy.decision import PolicyConfig
from policy.rules import RuleAction, RulesEngine
from policy.threshold import ThresholdPolicy, apply_policy, realised_cost
from training.build_features import load_features
from training.model_io import ModelArtifact

LOG = get_logger(__name__)

ACTIONS = (DecisionType.APPROVE.value, DecisionType.REVIEW.value, DecisionType.DECLINE.value)
SEVERITY = {
    DecisionType.APPROVE.value: 0,
    DecisionType.REVIEW.value: 1,
    DecisionType.DECLINE.value: 2,
}


@dataclass
class PolicyRun:
    """One policy applied to one window."""

    name: str
    actions: npt.NDArray[Any]
    scores: npt.NDArray[Any]
    cost: npt.NDArray[Any]

    def rate(self, action: str) -> float:
        return float((self.actions == action).mean())


def run_policy(
    config: PolicyConfig,
    frame: pd.DataFrame,
    costs: CostConfig,
    models: dict[str, ModelArtifact],
    name: str | None = None,
) -> PolicyRun:
    artifact = models.setdefault(
        config.champion, ModelArtifact.load(config.champion, get_settings().models_path)
    )
    matrix = np.nan_to_num(artifact.matrix(frame), nan=0.0, posinf=0.0, neginf=0.0)
    scores = artifact.predict(matrix)

    thresholds = ThresholdPolicy.load(resolve_path(config.thresholds_path))
    amounts = frame["amount"].to_numpy(dtype=float)
    model_actions = apply_policy(thresholds, scores, amounts)

    rules = RulesEngine.load(config.rules_path)
    hits = rules.evaluate_frame(frame)
    rule_actions = hits["rule_verdict"].fillna(DecisionType.APPROVE.value).to_numpy().astype(object)

    combined = np.where(
        np.vectorize(SEVERITY.get)(rule_actions) > np.vectorize(SEVERITY.get)(model_actions),
        rule_actions,
        model_actions,
    ).astype(object)
    override_ids = {rule.rule_id for rule in rules.rules if rule.action is RuleAction.APPROVE}
    if override_ids:
        combined[hits["rule_id"].isin(override_ids).to_numpy()] = DecisionType.APPROVE.value

    cost = realised_cost(frame["is_fraud"].to_numpy(), amounts, combined, costs)
    return PolicyRun(name=name or config.version, actions=combined, scores=scores, cost=cost)


def transition_matrix(baseline: npt.NDArray[Any], candidate: npt.NDArray[Any]) -> pd.DataFrame:
    matrix = pd.DataFrame(0, index=list(ACTIONS), columns=list(ACTIONS), dtype=int)
    for before in ACTIONS:
        for after in ACTIONS:
            matrix.loc[before, after] = int(((baseline == before) & (candidate == after)).sum())
    matrix.index.name = "incumbent"
    return matrix


def compare(
    frame: pd.DataFrame,
    baseline: PolicyRun,
    candidate: PolicyRun,
    costs: CostConfig,
) -> dict[str, Any]:
    y_true = frame["is_fraud"].to_numpy().astype(int)
    amounts = frame["amount"].to_numpy(dtype=float)
    fraud = y_true == 1
    legit = ~fraud

    stopped_before = baseline.actions != DecisionType.APPROVE.value
    stopped_after = candidate.actions != DecisionType.APPROVE.value
    declined_before = baseline.actions == DecisionType.DECLINE.value
    declined_after = candidate.actions == DecisionType.DECLINE.value

    newly_caught = fraud & ~stopped_before & stopped_after
    newly_missed = fraud & stopped_before & ~stopped_after
    new_false_declines = legit & ~declined_before & declined_after
    recovered_customers = legit & declined_before & ~declined_after

    rows = len(frame)
    delta_cost_per_txn = float(candidate.cost.mean() - baseline.cost.mean())

    payload: dict[str, Any] = {
        "window": {
            "rows": int(rows),
            "frauds": int(fraud.sum()),
            "fraud_value": float(amounts[fraud].sum()),
            "start": str(frame["event_ts"].min()),
            "end": str(frame["event_ts"].max()),
        },
        "incumbent": {
            "name": baseline.name,
            "review_rate": baseline.rate(DecisionType.REVIEW.value),
            "decline_rate": baseline.rate(DecisionType.DECLINE.value),
            "fraud_stopped": int((fraud & stopped_before).sum()),
            "fraud_value_stopped": float(amounts[fraud & stopped_before].sum()),
            "cost_per_txn": float(baseline.cost.mean()),
        },
        "candidate": {
            "name": candidate.name,
            "review_rate": candidate.rate(DecisionType.REVIEW.value),
            "decline_rate": candidate.rate(DecisionType.DECLINE.value),
            "fraud_stopped": int((fraud & stopped_after).sum()),
            "fraud_value_stopped": float(amounts[fraud & stopped_after].sum()),
            "cost_per_txn": float(candidate.cost.mean()),
        },
        "delta": {
            "decisions_changed": int((baseline.actions != candidate.actions).sum()),
            "decisions_changed_pct": float((baseline.actions != candidate.actions).mean()),
            "additional_fraud_caught": int(newly_caught.sum()),
            "additional_fraud_value_caught": float(amounts[newly_caught].sum()),
            "fraud_newly_missed": int(newly_missed.sum()),
            "fraud_value_newly_missed": float(amounts[newly_missed].sum()),
            "additional_false_declines": int(new_false_declines.sum()),
            "false_declines_recovered": int(recovered_customers.sum()),
            "additional_reviews": int(
                (candidate.actions == DecisionType.REVIEW.value).sum()
                - (baseline.actions == DecisionType.REVIEW.value).sum()
            ),
            "cost_per_txn_delta": delta_cost_per_txn,
            "expected_annual_value_delta": -delta_cost_per_txn * costs.annual_volume,
        },
    }

    if "fraud_type" in frame.columns:
        typology = (
            pd.DataFrame(
                {
                    "fraud_type": frame["fraud_type"].fillna("legit"),
                    "caught_before": stopped_before & fraud,
                    "caught_after": stopped_after & fraud,
                    "is_fraud": fraud,
                }
            )
            .groupby("fraud_type", observed=True)
            .agg(
                frauds=("is_fraud", "sum"),
                caught_incumbent=("caught_before", "sum"),
                caught_candidate=("caught_after", "sum"),
            )
        )
        typology = typology[typology["frauds"] > 0]
        payload["by_typology"] = typology.reset_index().to_dict(orient="records")

    payload["transition_matrix"] = transition_matrix(baseline.actions, candidate.actions).to_dict()
    payload["recommendation"] = (
        "SHIP" if payload["delta"]["expected_annual_value_delta"] > 0 else "DO NOT SHIP"
    )
    return payload


def to_markdown(payload: dict[str, Any]) -> str:
    window = payload["window"]
    delta = payload["delta"]
    lines = [
        f"# Backtest: {payload['candidate']['name']} vs {payload['incumbent']['name']}",
        "",
        f"Window: {window['start'][:19]} -> {window['end'][:19]} "
        f"({window['rows']:,} transactions, {window['frauds']:,} frauds, "
        f"Rs.{window['fraud_value']:,.0f} at risk)",
        "",
        "| metric | incumbent | candidate |",
        "|---|---:|---:|",
    ]
    for key, label in (
        ("review_rate", "review rate"),
        ("decline_rate", "decline rate"),
        ("fraud_stopped", "fraud stopped"),
        ("fraud_value_stopped", "fraud value stopped"),
        ("cost_per_txn", "cost per transaction"),
    ):
        incumbent = payload["incumbent"][key]
        candidate = payload["candidate"][key]
        formatter = ",.4f" if isinstance(incumbent, float) and abs(incumbent) < 100 else ",.0f"
        lines.append(f"| {label} | {incumbent:{formatter}} | {candidate:{formatter}} |")

    lines += [
        "",
        "## What changes",
        "",
        f"- decisions changed: **{delta['decisions_changed']:,}** ({delta['decisions_changed_pct']:.3%})",
        f"- additional fraud caught: **{delta['additional_fraud_caught']:,}** "
        f"(Rs.{delta['additional_fraud_value_caught']:,.0f})",
        f"- fraud newly missed: {delta['fraud_newly_missed']:,} "
        f"(Rs.{delta['fraud_value_newly_missed']:,.0f})",
        f"- additional false declines: {delta['additional_false_declines']:,}",
        f"- false declines recovered: {delta['false_declines_recovered']:,}",
        f"- additional reviews queued: {delta['additional_reviews']:,}",
        "",
        f"**Net expected annual value: Rs.{delta['expected_annual_value_delta']:,.0f} "
        f"-> {payload['recommendation']}**",
        "",
        "## Decision transitions",
        "",
    ]
    matrix = pd.DataFrame(payload["transition_matrix"])
    lines.append(matrix.to_markdown())
    if "by_typology" in payload:
        lines += [
            "",
            "## By fraud typology",
            "",
            pd.DataFrame(payload["by_typology"]).to_markdown(index=False),
        ]
    return "\n".join(lines) + "\n"


def run(
    candidate_policy: str,
    baseline_policy: str | None = None,
    days: int = 30,
    costs_config: str | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    costs = CostConfig.load(costs_config or settings.costs_config)
    frame, _ = load_features()
    frame = frame.sort_values("ts_ms", kind="stable").reset_index(drop=True)

    timestamps = pd.to_datetime(frame["event_ts"], utc=True)
    cutoff = timestamps.max() - pd.Timedelta(days=days)
    window = frame[timestamps >= cutoff].reset_index(drop=True)
    LOG.info("backtest_window", rows=len(window), days=days)

    models: dict[str, ModelArtifact] = {}
    baseline_config = PolicyConfig.load(baseline_policy or settings.policy_config)
    candidate_config = PolicyConfig.load(candidate_policy)

    baseline_run = run_policy(baseline_config, window, costs, models, baseline_config.version)
    candidate_run = run_policy(candidate_config, window, costs, models, candidate_config.version)
    payload = compare(window, baseline_run, candidate_run, costs)

    reports = settings.reports_path
    reports.mkdir(parents=True, exist_ok=True)
    stem = f"backtest_{candidate_config.version}"
    (reports / f"{stem}.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    (reports / f"{stem}.md").write_text(to_markdown(payload), encoding="utf-8")
    LOG.info("backtest_complete", recommendation=payload["recommendation"])
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Counterfactual policy backtest")
    parser.add_argument("--policy", required=True, help="candidate policy yaml")
    parser.add_argument("--baseline", default=None, help="incumbent policy yaml")
    parser.add_argument("--days", type=int, default=30)
    args = parser.parse_args(argv)

    payload = run(args.policy, args.baseline, args.days)
    print(to_markdown(payload))
    print(f"report -> {Path(get_settings().reports_path)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
