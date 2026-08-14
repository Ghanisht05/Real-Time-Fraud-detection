"""`make thresholds`: fit the operating point and quantify rules vs model vs hybrid.

Outputs (all regenerated from this script -- no hand-written numbers):
  artifacts/thresholds.json          the fitted operating point
  reports/threshold_sweep_*.csv      expected annual loss across the grid
  reports/threshold_sweep.png        the chart the operating point is argued from
  reports/hybrid_lift.csv/.md        rules-only vs model-only vs hybrid
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from core.config import ARTIFACT_DIR, CostConfig, get_settings, resolve_path
from core.logging_setup import get_logger
from core.schema import DecisionType
from policy.decision import PolicyConfig
from policy.rules import RuleAction, RulesEngine
from policy.threshold import (
    DEFAULT_BANDS,
    ThresholdPolicy,
    apply_policy,
    fit_thresholds,
    realised_cost,
)
from training.build_features import load_features
from training.model_io import ModelArtifact
from training.splits import out_of_time_split

LOG = get_logger(__name__)


def _score(artifact: ModelArtifact, frame: pd.DataFrame) -> npt.NDArray[Any]:
    matrix = np.nan_to_num(artifact.matrix(frame), nan=0.0, posinf=0.0, neginf=0.0)
    return artifact.predict(matrix)


def hybrid_lift(
    frame: pd.DataFrame,
    scores: npt.NDArray[Any],
    policy: ThresholdPolicy,
    rules: RulesEngine,
    costs: CostConfig,
) -> pd.DataFrame:
    """Rules alone vs model alone vs the hybrid, on the same window.

    This is the table that answers "is the rules engine earning its keep?".
    """
    y_true = frame["is_fraud"].to_numpy().astype(int)
    amounts = frame["amount"].to_numpy(dtype=float)

    rule_hits = rules.evaluate_frame(frame)
    rule_actions = np.where(
        rule_hits["rule_verdict"].isna(),
        DecisionType.APPROVE.value,
        rule_hits["rule_verdict"].fillna(DecisionType.APPROVE.value),
    ).astype(object)
    # A trusted-path APPROVE is not a decision the rules layer makes alone.
    model_actions = apply_policy(policy, scores, amounts)

    severity = {
        DecisionType.APPROVE.value: 0,
        DecisionType.REVIEW.value: 1,
        DecisionType.DECLINE.value: 2,
    }
    override_ids = {rule.rule_id for rule in rules.rules if rule.action is RuleAction.APPROVE}
    hybrid = np.where(
        np.vectorize(severity.get)(rule_actions) > np.vectorize(severity.get)(model_actions),
        rule_actions,
        model_actions,
    ).astype(object)
    if override_ids:
        overridden = rule_hits["rule_id"].isin(override_ids).to_numpy()
        hybrid[overridden] = DecisionType.APPROVE.value

    rows: list[dict[str, Any]] = []
    for name, actions in (
        ("rules_only", rule_actions),
        ("model_only", model_actions),
        ("hybrid", hybrid),
    ):
        flagged = actions != DecisionType.APPROVE.value
        declined = actions == DecisionType.DECLINE.value
        caught = flagged & (y_true == 1)
        cost = realised_cost(y_true, amounts, actions, costs)
        rows.append(
            {
                "strategy": name,
                "review_rate": float((actions == DecisionType.REVIEW.value).mean()),
                "decline_rate": float(declined.mean()),
                "fraud_recall": float(caught.sum() / max(1, (y_true == 1).sum())),
                "value_detection_rate": float(
                    amounts[caught].sum() / max(1e-9, amounts[y_true == 1].sum())
                ),
                "precision": float(caught.sum() / max(1, flagged.sum())),
                "alert_to_fraud_ratio": float(flagged.sum() / max(1, caught.sum())),
                "cost_per_txn": float(cost.mean()),
                "expected_annual_cost": float(cost.mean() * costs.annual_volume),
            }
        )
    table = pd.DataFrame(rows)
    approve_all_cost = realised_cost(
        y_true, amounts, np.full(len(y_true), DecisionType.APPROVE.value, dtype=object), costs
    ).mean()
    table["annual_saving_vs_approve_all"] = (
        approve_all_cost - table["cost_per_txn"]
    ) * costs.annual_volume
    return table


def rule_breakdown(frame: pd.DataFrame, rules: RulesEngine) -> pd.DataFrame:
    """Fire rate and precision per rule.

    Aggregate lift hides which rule is earning its keep.  A rule that fires on
    3% of traffic at 2% precision is a false-decline machine and shows up here
    immediately.
    """
    hits = rules.evaluate_frame(frame)
    y_true = frame["is_fraud"].to_numpy().astype(int)
    amounts = frame["amount"].to_numpy(dtype=float)
    rows = []
    for rule in rules.rules:
        fired = hits[rule.rule_id].to_numpy()
        n_fired = int(fired.sum())
        caught = int((fired & (y_true == 1)).sum())
        rows.append(
            {
                "rule_id": rule.rule_id,
                "action": rule.action.value,
                "description": rule.description,
                "fire_rate": float(fired.mean()),
                "fired": n_fired,
                "frauds_hit": caught,
                "precision": (caught / n_fired) if n_fired else 0.0,
                "recall_of_all_fraud": caught / max(1, int((y_true == 1).sum())),
                "fraud_value_hit": float(amounts[fired & (y_true == 1)].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("fire_rate", ascending=False).reset_index(drop=True)


def plot_sweep(sweeps: dict[str, pd.DataFrame], policy: ThresholdPolicy, path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bands = [name for name in sweeps if name in policy.bands]
    figure, axes = plt.subplots(
        1, max(1, len(bands)), figsize=(5 * max(1, len(bands)), 4), squeeze=False
    )
    for index, band in enumerate(bands):
        table = sweeps[band]
        entry = policy.bands[band]
        best_decline = entry.decline_threshold
        slice_at_decline = table[np.isclose(table["decline_threshold"], best_decline)]
        axis = axes[0][index]
        axis.plot(
            slice_at_decline["review_threshold"],
            slice_at_decline["expected_annual_cost"] / 1e7,
            marker="o",
            markersize=3,
        )
        axis.axvline(entry.review_threshold, color="crimson", linestyle="--", linewidth=1)
        axis.set_title(f"{band} band (decline @ {best_decline:.2f})")
        axis.set_xlabel("review threshold")
        axis.set_ylabel("expected annual cost (Rs. crore)")
        axis.grid(alpha=0.3)
    figure.suptitle("Expected annual loss vs review threshold, by amount band")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def run(
    policy_config: str | None = None,
    costs_config: str | None = None,
    output: str | None = None,
    bands: tuple[tuple[str, float, float], ...] = DEFAULT_BANDS,
) -> dict[str, Any]:
    settings = get_settings()
    config = PolicyConfig.load(policy_config or settings.policy_config)
    costs = CostConfig.load(costs_config or settings.costs_config)
    rules = RulesEngine.load(config.rules_path)

    frame, _ = load_features()
    frame = frame.sort_values("ts_ms", kind="stable").reset_index(drop=True)
    split = out_of_time_split(frame)

    champion = ModelArtifact.load(config.champion, settings.models_path)
    unknown = rules.validate(champion.feature_names)
    if unknown:
        raise SystemExit(f"rules reference unknown names: {unknown}")

    validation = frame[split.validation]
    validation_scores = _score(champion, validation)
    policy, sweeps = fit_thresholds(
        validation["is_fraud"].to_numpy(),
        validation_scores,
        validation["amount"].to_numpy(dtype=float),
        costs,
        bands=bands,
        fitted_on="validation",
    )
    threshold_path = resolve_path(output or config.thresholds_path)
    policy.save(threshold_path)

    reports = settings.reports_path
    reports.mkdir(parents=True, exist_ok=True)
    for band, table in sweeps.items():
        table.to_csv(reports / f"threshold_sweep_{band}.csv", index=False)
    plot_sweep(sweeps, policy, reports / "threshold_sweep.png")

    # Report the operating point on the *test* window, once.
    test = frame[split.test]
    test_scores = _score(champion, test)
    lift = hybrid_lift(test, test_scores, policy, rules, costs)
    lift.to_csv(reports / "hybrid_lift.csv", index=False)
    rules_table = rule_breakdown(test, rules)
    rules_table.to_csv(reports / "rule_breakdown.csv", index=False)
    (reports / "hybrid_lift.md").write_text(
        "# Rules vs model vs hybrid (test window)\n\n"
        + lift.to_markdown(index=False, floatfmt=".4f")
        + "\n\n## Per-rule contribution\n\n"
        + rules_table.drop(columns=["description"]).to_markdown(index=False, floatfmt=".4f")
        + "\n",
        encoding="utf-8",
    )

    summary = {
        "policy_version": config.version,
        "thresholds": policy.as_dict(),
        "hybrid_lift": lift.to_dict(orient="records"),
        "rule_breakdown": rules_table.to_dict(orient="records"),
        "test_rows": len(test),
        "test_frauds": int(test["is_fraud"].sum()),
    }
    (ARTIFACT_DIR / "threshold_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    LOG.info("thresholds_saved", path=str(threshold_path))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit cost-based thresholds")
    parser.add_argument("--policy", default=None)
    parser.add_argument("--costs", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    summary = run(args.policy, args.costs, args.output)
    print("\nAmount-banded operating point (fitted on validation):")
    print(f"{'band':<12}{'review':>10}{'decline':>10}{'review%':>10}{'decline%':>10}{'rows':>10}")
    for name, entry in summary["thresholds"]["bands"].items():
        print(
            f"{name:<12}{entry['review_threshold']:>10.3f}{entry['decline_threshold']:>10.3f}"
            f"{entry['review_rate']:>10.4f}{entry['decline_rate']:>10.4f}{entry['rows']:>10,}"
        )
    print("\nRules vs model vs hybrid (test window):")
    table = pd.DataFrame(summary["hybrid_lift"])
    print(table.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
