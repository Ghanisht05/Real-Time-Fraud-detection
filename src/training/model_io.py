"""Model artefacts: one directory per model, loadable by the serving process.

An artefact carries the feature list it was trained on.  Serving builds its
vector from that list, so a registry change that the model has not seen fails
loudly at load time instead of silently scrambling column order.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd

from core.config import ARTIFACT_DIR


@dataclass
class ModelArtifact:
    name: str
    version: str
    kind: str  # "lightgbm" | "logistic_regression"
    model: Any
    feature_names: list[str]
    # Probability calibration fitted on the *validation* window only.
    calibrator: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # -- inference --------------------------------------------------------
    def raw_scores(self, matrix: npt.NDArray[Any]) -> npt.NDArray[Any]:
        if self.kind == "lightgbm":
            booster = self._serving_booster
            if booster is not None:
                # Go straight to the booster.  LGBMClassifier.predict_proba adds
                # sklearn input validation and a column stack on every call,
                # which costs several milliseconds *per single-row request* --
                # material against a 50ms budget, invisible in batch scoring.
                return np.asarray(
                    booster.predict(matrix, num_iteration=self._best_iteration), dtype=float
                ).ravel()
        return np.asarray(self.model.predict_proba(matrix)[:, 1], dtype=float)

    @property
    def _best_iteration(self) -> int | None:
        value = self.metadata.get("best_iteration") or getattr(self.model, "best_iteration_", None)
        return int(value) if value else None

    @property
    def _serving_booster(self) -> Any | None:
        """The booster, pinned to a single thread.

        Scoring one row across N OpenMP threads costs more in fork/join than
        the work itself -- measured at several milliseconds per request, which
        is most of a 50ms budget spent on scheduling.  Batch training still
        uses every core; only the serving path is pinned.
        """
        booster = getattr(self, "_pinned_booster", None)
        if booster is None:
            booster = getattr(self.model, "booster_", None)
            if booster is not None:
                # Set on the params dict rather than via reset_parameter(),
                # which segfaults on a booster loaded without training data.
                booster.params = {**(booster.params or {}), "num_threads": 1}
            object.__setattr__(self, "_pinned_booster", booster)
        return booster

    def predict(self, matrix: npt.NDArray[Any]) -> npt.NDArray[Any]:
        scores = self.raw_scores(matrix)
        if self.calibrator is not None:
            scores = np.asarray(self.calibrator.predict(scores), dtype=float)
        return np.clip(scores, 0.0, 1.0)

    def predict_frame(self, frame: pd.DataFrame) -> npt.NDArray[Any]:
        return self.predict(self.matrix(frame))

    def matrix(self, frame: pd.DataFrame) -> npt.NDArray[Any]:
        missing = [name for name in self.feature_names if name not in frame.columns]
        if missing:
            raise KeyError(f"{self.name} needs features the frame does not have: {missing}")
        return frame[self.feature_names].to_numpy(dtype=np.float64)

    def vector(self, features: dict[str, float]) -> npt.NDArray[Any]:
        """Single-row matrix in the model's own feature order."""
        return np.fromiter(
            (float(features.get(name, 0.0)) for name in self.feature_names),
            dtype=np.float64,
            count=len(self.feature_names),
        ).reshape(1, -1)

    # -- persistence ------------------------------------------------------
    def save(self, root: str | Path | None = None) -> Path:
        directory = Path(root or ARTIFACT_DIR / "models") / self.name
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, directory / "model.joblib")
        if self.calibrator is not None:
            joblib.dump(self.calibrator, directory / "calibrator.joblib")
        payload = {
            "name": self.name,
            "version": self.version,
            "kind": self.kind,
            "feature_names": self.feature_names,
            "metadata": self.metadata,
            "has_calibrator": self.calibrator is not None,
        }
        (directory / "model_card.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return directory

    @classmethod
    def load(cls, name: str, root: str | Path | None = None) -> ModelArtifact:
        directory = Path(root or ARTIFACT_DIR / "models") / name
        card_path = directory / "model_card.json"
        if not card_path.exists():
            raise FileNotFoundError(f"no model artefact at {directory} - run `make train` first")
        payload = json.loads(card_path.read_text(encoding="utf-8"))
        calibrator = (
            joblib.load(directory / "calibrator.joblib") if payload.get("has_calibrator") else None
        )
        return cls(
            name=payload["name"],
            version=payload["version"],
            kind=payload["kind"],
            model=joblib.load(directory / "model.joblib"),
            feature_names=list(payload["feature_names"]),
            calibrator=calibrator,
            metadata=dict(payload.get("metadata", {})),
        )

    @staticmethod
    def available(root: str | Path | None = None) -> list[str]:
        directory = Path(root or ARTIFACT_DIR / "models")
        if not directory.exists():
            return []
        return sorted(
            child.name for child in directory.iterdir() if (child / "model_card.json").exists()
        )
