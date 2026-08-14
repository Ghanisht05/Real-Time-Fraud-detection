"""Paths, environment settings and YAML config loading.

Everything tunable lives in ``configs/*.yaml``; everything environment-specific
(hostnames, ports) lives in env vars with sane local defaults.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_project_root() -> Path:
    override = os.environ.get("FRAUD_PROJECT_ROOT")
    if override:
        return Path(override).resolve()
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "pyproject.toml").exists():
            return candidate
    return here.parents[2]  # pragma: no cover


PROJECT_ROOT = _find_project_root()
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
REPORT_DIR = PROJECT_ROOT / "reports"


class Settings(BaseSettings):
    """Runtime wiring.  Overridable with ``FRAUD_*`` environment variables."""

    model_config = SettingsConfigDict(env_prefix="FRAUD_", extra="ignore")

    redis_url: str = "redis://localhost:6379/0"
    # "fake" runs an in-process Redis (fakeredis) so the whole stack works
    # without Docker; "real" talks to redis_url.  Semantics are identical.
    redis_backend: str = "fake"

    kafka_brokers: str = "localhost:19092"
    # "kafka" -> Redpanda; "memory" -> in-process/file-backed bus for local runs.
    bus_backend: str = "memory"
    topic_transactions: str = "transactions"
    topic_decisions: str = "decisions"

    mlflow_tracking_uri: str = ""
    api_host: str = "0.0.0.0"
    api_port: int = 8080

    model_dir: str = ""
    data_dir: str = ""
    report_dir: str = ""

    policy_config: str = "configs/policy_v1.yaml"
    rules_config: str = "configs/rules.yaml"
    costs_config: str = "configs/costs.yaml"
    simulator_config: str = "configs/simulator.yaml"
    features_config: str = "configs/features.yaml"

    log_level: str = "INFO"
    log_json: bool = True

    @property
    def models_path(self) -> Path:
        return Path(self.model_dir) if self.model_dir else ARTIFACT_DIR / "models"

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir) if self.data_dir else DATA_DIR

    @property
    def reports_path(self) -> Path:
        return Path(self.report_dir) if self.report_dir else REPORT_DIR

    @property
    def mlflow_uri(self) -> str:
        # Local SQLite rather than the file store: MLflow put the filesystem
        # backend into maintenance mode and now refuses it outright.  Still no
        # server, still a single file inside artifacts/.
        if self.mlflow_tracking_uri:
            return self.mlflow_tracking_uri
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{(ARTIFACT_DIR / 'mlflow.db').as_posix()}"

    @property
    def mlflow_artifact_root(self) -> str:
        path = ARTIFACT_DIR / "mlruns"
        path.mkdir(parents=True, exist_ok=True)
        return path.as_uri()


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def resolve_path(path: str | Path) -> Path:
    """Resolve a possibly-relative config path against the project root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)


def load_yaml(path: str | Path) -> dict[str, Any]:
    resolved = resolve_path(path)
    with resolved.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise TypeError(f"{resolved} must contain a YAML mapping")
    return loaded


class CostConfig(BaseModel):
    """Business cost parameters used by the expected-value threshold search."""

    currency: str = "INR"
    chargeback_multiplier: float = Field(
        1.15, description="Fraud loss as a multiple of the transaction amount (incl. fees)."
    )
    margin: float = Field(0.02, description="Revenue margin retained on an approved legit txn.")
    friction_rate: float = Field(
        6.0,
        description="Lifetime-value multiplier for annoying a good customer with a false decline.",
    )
    review_cost: float = Field(45.0, description="Fully loaded analyst cost of one manual review.")
    review_catch_rate: float = Field(
        0.85, description="Fraction of fraud that a manual review correctly stops."
    )
    review_false_positive_friction: float = Field(
        0.15, description="Share of the false-decline penalty incurred by reviewing a good txn."
    )
    annual_volume: int = Field(
        50_000_000, description="Annual transaction count used to extrapolate expected loss."
    )
    review_capacity_rate: float = Field(
        0.01, description="Share of volume the fraud team can manually review."
    )

    @classmethod
    def load(cls, path: str | Path | None = None) -> CostConfig:
        settings = get_settings()
        return cls(**load_yaml(path or settings.costs_config))
