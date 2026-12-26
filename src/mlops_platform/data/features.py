"""Feature engineering for fraud and risk scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlops_platform.constants import MODEL_FEATURE_COLUMNS, RAW_FEATURE_COLUMNS


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add model features derived from raw transaction attributes."""
    missing = [column for column in RAW_FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Cannot engineer features; missing columns: {missing}")

    engineered = frame.copy()
    amount = engineered["amount"].astype(float)
    avg_amount = engineered["avg_amount_7d"].astype(float).clip(lower=0.01)
    hour = engineered["hour_of_day"].astype(int)

    engineered["log_amount"] = np.log1p(amount)
    engineered["amount_to_avg_ratio"] = amount / avg_amount
    engineered["is_night"] = ((hour < 6) | (hour >= 22)).astype(np.int8)
    engineered["high_velocity"] = (engineered["velocity_1h"].astype(int) >= 3).astype(np.int8)
    engineered["young_account"] = (engineered["account_age_days"].astype(int) < 90).astype(np.int8)
    return engineered


def model_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the ordered feature matrix expected by the trained model."""
    engineered = engineer_features(frame)
    return engineered.loc[:, list(MODEL_FEATURE_COLUMNS)].astype(float)
