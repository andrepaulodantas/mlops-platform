"""In-memory buffer of recent production features for online PSI gauges."""

from __future__ import annotations

from collections import deque
from threading import Lock

import pandas as pd

from mlops_platform.constants import MODEL_FEATURE_COLUMNS
from mlops_platform.data.features import engineer_features
from mlops_platform.monitoring.drift import population_stability_index


class FeatureBuffer:
    """Keep the latest scored feature rows and compute PSI against a reference."""

    def __init__(self, maxlen: int) -> None:
        self._rows: deque[dict[str, float]] = deque(maxlen=maxlen)
        self._lock = Lock()

    def add_frame(self, frame: pd.DataFrame) -> None:
        engineered = engineer_features(frame)
        records = engineered.loc[:, list(MODEL_FEATURE_COLUMNS)].astype(float).to_dict("records")
        typed_records = [{str(key): float(value) for key, value in row.items()} for row in records]
        with self._lock:
            self._rows.extend(typed_records)

    def __len__(self) -> int:
        with self._lock:
            return len(self._rows)

    def psi_by_feature(self, reference: pd.DataFrame) -> dict[str, float]:
        with self._lock:
            if len(self._rows) < 50:
                return {}
            production = pd.DataFrame(list(self._rows))
        ref_features = (
            engineer_features(reference) if "log_amount" not in reference.columns else reference
        )
        scores: dict[str, float] = {}
        for column in MODEL_FEATURE_COLUMNS:
            scores[column] = population_stability_index(
                ref_features[column].astype(float).to_numpy(),
                production[column].astype(float).to_numpy(),
            )
        return scores
