"""Application and pipeline configuration loaded from environment and YAML."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the inference API and supporting jobs."""

    model_config = SettingsConfigDict(
        env_prefix="MLOPS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "mlops-platform"
    environment: str = "local"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000

    model_uri: str = ""
    local_model_dir: Path = Path("artifacts/models/production")
    canary_model_dir: Path = Path("artifacts/models/canary")
    canary_traffic_percent: int = Field(default=0, ge=0, le=100)
    shadow_enabled: bool = False
    shadow_model_dir: Path = Path("artifacts/models/canary")

    mlflow_tracking_uri: str = ""
    mlflow_model_name: str = "fraud-risk-scorer"
    reference_features_path: Path = Path("artifacts/models/production/reference_features.parquet")

    prediction_buffer_size: int = Field(default=1000, ge=50)
    drift_psi_threshold: float = 0.20
    request_timeout_seconds: float = 5.0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached settings instance."""
    return Settings()


def mapping(params: dict[str, Any], key: str) -> dict[str, Any]:
    """Return a nested parameter mapping."""
    value = params[key]
    if not isinstance(value, dict):
        raise TypeError(f"Parameter '{key}' must be a mapping")
    return value


def load_params(path: Path | str = "params.yaml") -> dict[str, Any]:
    """Load pipeline parameters from a YAML file."""
    params_path = Path(path)
    if not params_path.exists():
        raise FileNotFoundError(f"Parameters file not found: {params_path}")
    with params_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Parameters file must contain a mapping: {params_path}")
    return payload
