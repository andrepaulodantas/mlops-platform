"""Scoring helpers that convert feature rows into risk decisions."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.base import ClassifierMixin

from mlops_platform.constants import RISK_HIGH_THRESHOLD, RISK_LOW_THRESHOLD
from mlops_platform.data.features import model_matrix
from mlops_platform.models.registry import LoadedModel


@dataclass(frozen=True)
class ScoreResult:
    """Single-row scoring output."""

    fraud_probability: float
    is_fraud: bool
    risk_label: str
    model_version: str
    model_channel: str


def risk_label(probability: float) -> str:
    if probability >= RISK_HIGH_THRESHOLD:
        return "high"
    if probability >= RISK_LOW_THRESHOLD:
        return "medium"
    return "low"


def score_frame(model: ClassifierMixin, frame: pd.DataFrame, threshold: float) -> list[float]:
    """Return fraud probabilities for a raw or engineered feature frame."""
    matrix = model_matrix(frame)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(matrix)[:, 1]
    else:
        probabilities = model.predict(matrix)
    return [float(value) for value in probabilities]


def score_loaded_model(loaded: LoadedModel, frame: pd.DataFrame) -> list[ScoreResult]:
    """Score a frame with a loaded registry model."""
    probabilities = score_frame(loaded.model, frame, loaded.metadata.threshold)
    results: list[ScoreResult] = []
    for probability in probabilities:
        results.append(
            ScoreResult(
                fraud_probability=probability,
                is_fraud=probability >= loaded.metadata.threshold,
                risk_label=risk_label(probability),
                model_version=loaded.metadata.model_version,
                model_channel=loaded.channel,
            )
        )
    return results
