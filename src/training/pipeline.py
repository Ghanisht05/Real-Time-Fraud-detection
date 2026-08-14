"""Training pipeline: baseline LR, LightGBM champion, MLflow, one test report.

Discipline enforced here:
  * out-of-time split only;
  * model selection on the validation window;
  * probability calibration fitted on validation, never on test;
  * the test window is scored once, at the end;
  * a card-grouped run is trained as well, purely to quantify entity leakage.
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
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.config import get_settings
from core.logging_setup import get_logger
from features.definitions import get_registry
from training.build_features import load_features
from training.evaluate import Evaluation, evaluate, lift_table, pr_curve
from training.model_io import ModelArtifact
from training.splits import Split, describe, entity_overlap, grouped_split, out_of_time_split

LOG = get_logger(__name__)

CHAMPION = "lgbm_v1"
CHALLENGER = "logreg_v1"


@dataclass
class TrainedModel:
    artifact: ModelArtifact
    validation: Evaluation
    test: Evaluation


def _sanitise(matrix: npt.NDArray[Any]) -> npt.NDArray[Any]:
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)


def train_logistic_regression(
    X_train: npt.NDArray[Any], y_train: npt.NDArray[Any], feature_names: list[str]
) -> ModelArtifact:
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    C=0.5,
                    class_weight="balanced",
                    solver="lbfgs",
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(_sanitise(X_train), y_train)
    return ModelArtifact(
        name=CHALLENGER,
        version="1.0.0",
        kind="logistic_regression",
        model=pipeline,
        feature_names=feature_names,
        metadata={"rows": len(y_train), "class_weight": "balanced"},
    )


def train_lightgbm(
    X_train: npt.NDArray[Any],
    y_train: npt.NDArray[Any],
    X_validation: npt.NDArray[Any],
    y_validation: npt.NDArray[Any],
    feature_names: list[str],
    params: dict[str, Any] | None = None,
) -> ModelArtifact:
    import lightgbm as lgb

    settings: dict[str, Any] = {
        "objective": "binary",
        "n_estimators": 600,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 80,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 5.0,
        "n_jobs": -1,
        "random_state": 42,
        "verbose": -1,
    }
    settings.update(params or {})
    model = lgb.LGBMClassifier(**settings)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_validation, y_validation)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(0)],
    )
    return ModelArtifact(
        name=CHAMPION,
        version="1.0.0",
        kind="lightgbm",
        model=model,
        feature_names=feature_names,
        metadata={
            "rows": len(y_train),
            "best_iteration": int(getattr(model, "best_iteration_", 0) or 0),
            "params": settings,
        },
    )


def fit_calibrator(scores: npt.NDArray[Any], y_true: npt.NDArray[Any]) -> IsotonicRegression:
    """Isotonic calibration on the validation window.

    Cost-based thresholds multiply probabilities by rupees, so the score has to
    *be* a probability, not just a ranking.
    """
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(scores, y_true)
    return calibrator


def _evaluate_artifact(
    artifact: ModelArtifact,
    frame: pd.DataFrame,
    mask: npt.NDArray[Any],
    window: str,
) -> Evaluation:
    subset = frame[mask]
    scores = artifact.predict(_sanitise(artifact.matrix(subset)))
    return evaluate(
        subset["is_fraud"].to_numpy(),
        scores,
        subset["amount"].to_numpy(),
        model=artifact.name,
        window=window,
        groups={
            "mcc": subset["mcc"].tolist(),
            "fraud_type": subset["fraud_type"].fillna("legit").tolist(),
        },
    )


def run(
    features_path: str | None = None,
    with_mlflow: bool = True,
    quick: bool = False,
) -> dict[str, Any]:
    registry = get_registry()
    settings = get_settings()
    frame, metadata = load_features(features_path) if features_path else load_features()
    frame = frame.sort_values("ts_ms", kind="stable").reset_index(drop=True)

    split = out_of_time_split(frame)
    feature_names = [name for name in registry.names if name in frame.columns]
    y = frame["is_fraud"].to_numpy().astype(int)
    X = _sanitise(frame[feature_names].to_numpy(dtype=np.float64))

    train, validation, test = split.train, split.validation, split.test
    LOG.info("training_started", sizes=split.sizes(), features=len(feature_names))

    challenger = train_logistic_regression(X[train], y[train], feature_names)
    champion = train_lightgbm(
        X[train],
        y[train],
        X[validation],
        y[validation],
        feature_names,
        params={"n_estimators": 120} if quick else None,
    )

    results: dict[str, TrainedModel] = {}
    for artifact in (champion, challenger):
        raw_validation = artifact.raw_scores(X[validation])
        artifact.calibrator = fit_calibrator(raw_validation, y[validation])
        artifact.metadata["calibrated_on"] = "validation"
        artifact.metadata["training_window"] = metadata.get("boundaries", {})
        results[artifact.name] = TrainedModel(
            artifact=artifact,
            validation=_evaluate_artifact(artifact, frame, validation, "validation"),
            test=_evaluate_artifact(artifact, frame, test, "test"),
        )
        artifact.metadata["test_pr_auc"] = results[artifact.name].test.pr_auc
        artifact.save(settings.models_path)

    # Entity-leakage probe: same recipe, but cards never cross the split.
    grouped = grouped_split(frame)
    grouped_model = train_lightgbm(
        X[grouped.train],
        y[grouped.train],
        X[grouped.validation],
        y[grouped.validation],
        feature_names,
        params={"n_estimators": 120} if quick else None,
    )
    grouped_evaluation = evaluate(
        y[grouped.test],
        grouped_model.predict(X[grouped.test]),
        frame.loc[grouped.test, "amount"].to_numpy(),
        model="lgbm_card_grouped",
        window="grouped_test",
    )

    report = _assemble_report(
        frame, split, results, grouped_evaluation, metadata, feature_names, champion
    )
    _write_report(report, results, frame, split)

    if with_mlflow:
        _log_to_mlflow(report, results, grouped_evaluation, settings.mlflow_uri)

    LOG.info(
        "training_complete",
        champion_test_pr_auc=round(results[CHAMPION].test.pr_auc, 5),
        challenger_test_pr_auc=round(results[CHALLENGER].test.pr_auc, 5),
        grouped_test_pr_auc=round(grouped_evaluation.pr_auc, 5),
    )
    return report


def _assemble_report(
    frame: pd.DataFrame,
    split: Split,
    results: dict[str, TrainedModel],
    grouped_evaluation: Evaluation,
    metadata: dict[str, Any],
    feature_names: list[str],
    champion: ModelArtifact,
) -> dict[str, Any]:
    importances: list[dict[str, Any]] = []
    booster_importance = getattr(champion.model, "feature_importances_", None)
    if booster_importance is not None:
        order = np.argsort(booster_importance)[::-1][:25]
        importances = [
            {"feature": feature_names[index], "gain": float(booster_importance[index])}
            for index in order
        ]

    return {
        "dataset": {
            "rows": len(frame),
            "frauds": int(frame["is_fraud"].sum()),
            "fraud_rate": float(frame["is_fraud"].mean()),
            "windows": describe(frame, split),
            "entity_overlap": entity_overlap(frame, split),
            "boundaries": metadata.get("boundaries", {}),
        },
        "models": {
            name: {
                "validation": trained.validation.headline(),
                "test": trained.test.headline(),
                "operating_points": [point.as_dict() for point in trained.test.operating_points],
            }
            for name, trained in results.items()
        },
        "entity_leakage_probe": grouped_evaluation.headline(),
        "top_features": importances,
        "n_features": len(feature_names),
    }


def _write_report(
    report: dict[str, Any],
    results: dict[str, TrainedModel],
    frame: pd.DataFrame,
    split: Split,
) -> None:
    reports = get_settings().reports_path
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "training_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )

    table = lift_table([trained.test for trained in results.values()])
    table.to_csv(reports / "model_comparison.csv", index=False)

    for name, trained in results.items():
        subset = frame[split.test]
        scores = trained.artifact.predict(_sanitise(trained.artifact.matrix(subset)))
        pr_curve(subset["is_fraud"].to_numpy(), scores).to_csv(
            reports / f"pr_curve_{name}.csv", index=False
        )
        for breakdown_name, breakdown_frame in trained.test.breakdowns.items():
            breakdown_frame.to_csv(reports / f"breakdown_{name}_{breakdown_name}.csv", index=False)


def _log_to_mlflow(
    report: dict[str, Any],
    results: dict[str, TrainedModel],
    grouped_evaluation: Evaluation,
    tracking_uri: str,
) -> None:
    try:
        import mlflow
    except ImportError:  # pragma: no cover
        LOG.warning("mlflow_unavailable")
        return

    mlflow.set_tracking_uri(tracking_uri)
    experiment = "fraud-engine"
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=get_settings().mlflow_artifact_root)
    mlflow.set_experiment(experiment)
    for name, trained in results.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params(
                {
                    "kind": trained.artifact.kind,
                    "n_features": report["n_features"],
                    "train_rows": report["dataset"]["windows"]["train"]["rows"],
                    "split": "out_of_time_70_15_15",
                    "calibration": "isotonic_on_validation",
                }
            )
            for window, payload in (("validation", trained.validation), ("test", trained.test)):
                for key, value in payload.headline().items():
                    if isinstance(value, int | float) and np.isfinite(float(value)):
                        # MLflow rejects '@' and '%' in metric names.
                        safe = key.replace("@", "_at_").replace("%", "pct").replace(".", "_")
                        mlflow.log_metric(f"{window}_{safe}", float(value))
            mlflow.log_dict(report, "training_report.json")
    with mlflow.start_run(run_name="lgbm_card_grouped"):
        mlflow.log_param("split", "grouped_by_card")
        mlflow.log_metric("test_pr_auc", grouped_evaluation.pr_auc)
    LOG.info("mlflow_logged", uri=tracking_uri)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the fraud models")
    parser.add_argument("--features", default=None)
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--quick", action="store_true", help="fewer trees, for smoke runs")
    args = parser.parse_args(argv)

    report = run(args.features, with_mlflow=not args.no_mlflow, quick=args.quick)
    print(
        f"\nTest window ({report['dataset']['windows']['test']['rows']:,} rows, "
        f"{report['dataset']['windows']['test']['fraud']:,} frauds)"
    )
    print(
        f"{'model':<14}{'PR-AUC':>9}{'ROC-AUC':>9}{'R@1%rev':>9}{'R@0.1%dec':>11}{'VDR@1%':>9}{'alerts/fraud':>14}"
    )
    for name, payload in report["models"].items():
        test = payload["test"]
        print(
            f"{name:<14}{test['pr_auc']:>9.4f}{test['roc_auc']:>9.4f}"
            f"{test['recall@review_1pct']:>9.4f}{test['recall@decline_0.1pct']:>11.4f}"
            f"{test['vdr@review_1pct']:>9.4f}{test['alert_to_fraud@review_1pct']:>14.1f}"
        )
    probe = report["entity_leakage_probe"]
    print(f"\ncard-grouped split PR-AUC (entity-leakage probe): {probe['pr_auc']:.4f}")
    print(f"artifacts -> {Path(get_settings().models_path)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
