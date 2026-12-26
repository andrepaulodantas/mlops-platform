"""Deterministic synthetic transaction dataset for fraud and risk scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mlops_platform.constants import (
    ID_COLUMN,
    MERCHANT_CATEGORIES,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -30.0, 30.0)
    result: np.ndarray = 1.0 / (1.0 + np.exp(-clipped))
    return result


def generate_transactions(
    n_samples: int,
    seed: int,
    fraud_rate_target: float = 0.12,
    drift: bool = False,
) -> pd.DataFrame:
    """Generate a labeled transaction table with a known fraud process.

    The generator is fully deterministic for a given seed so training, tests,
    and CI can run without external downloads.
    """
    if n_samples < 50:
        raise ValueError("n_samples must be at least 50")
    if not 0.01 <= fraud_rate_target <= 0.50:
        raise ValueError("fraud_rate_target must be between 0.01 and 0.50")

    rng = np.random.default_rng(seed)
    merchant_idx = rng.integers(0, len(MERCHANT_CATEGORIES), size=n_samples)
    merchant_risk = np.array(
        [0.05, 0.04, 0.06, 0.18, 0.16, 0.22, 0.24, 0.03, 0.08, 0.30],
        dtype=np.float64,
    )

    amount = rng.lognormal(mean=3.4 if not drift else 3.9, sigma=0.85, size=n_samples)
    hour = rng.integers(0, 24, size=n_samples)
    distance = rng.gamma(shape=1.6 if not drift else 2.4, scale=8.0, size=n_samples)
    txn_count_24h = rng.poisson(lam=3.2 if not drift else 5.1, size=n_samples)
    avg_amount_7d = np.clip(rng.lognormal(mean=3.2, sigma=0.55, size=n_samples), 5.0, None)
    is_international = rng.binomial(1, 0.08 if not drift else 0.18, size=n_samples)
    card_present = rng.binomial(1, 0.72 if not drift else 0.55, size=n_samples)
    account_age_days = rng.integers(7, 3650, size=n_samples)
    velocity_1h = rng.poisson(lam=0.7 if not drift else 1.4, size=n_samples)

    night = ((hour < 6) | (hour >= 22)).astype(np.float64)
    amount_ratio = amount / avg_amount_7d
    logit = (
        -4.40
        + 0.028 * np.clip(amount, 0, 800)
        + 0.95 * night
        + 0.055 * np.clip(distance, 0, 120)
        + 0.18 * txn_count_24h
        + 0.85 * np.clip(amount_ratio - 1.0, 0, 8)
        + 1.45 * is_international
        + 1.15 * (1 - card_present)
        + 1.25 * (account_age_days < 60).astype(np.float64)
        + 0.70 * velocity_1h
        + 3.2 * merchant_risk[merchant_idx]
    )
    low, high = -20.0, 20.0
    for _ in range(40):
        mid = (low + high) / 2.0
        rate = float(_sigmoid(logit + mid).mean())
        if rate > fraud_rate_target:
            high = mid
        else:
            low = mid
    probability = _sigmoid(logit + (low + high) / 2.0)
    labels = rng.binomial(1, probability)

    frame = pd.DataFrame(
        {
            ID_COLUMN: [f"txn-{seed}-{idx:07d}" for idx in range(n_samples)],
            "amount": np.round(amount, 2),
            "hour_of_day": hour.astype(np.int16),
            "merchant_category": merchant_idx.astype(np.int16),
            "distance_from_home_km": np.round(distance, 3),
            "txn_count_24h": txn_count_24h.astype(np.int16),
            "avg_amount_7d": np.round(avg_amount_7d, 2),
            "is_international": is_international.astype(np.int8),
            "card_present": card_present.astype(np.int8),
            "account_age_days": account_age_days.astype(np.int16),
            "velocity_1h": velocity_1h.astype(np.int16),
            TARGET_COLUMN: labels.astype(np.int8),
        }
    )
    ordered = [ID_COLUMN, *RAW_FEATURE_COLUMNS, TARGET_COLUMN]
    return frame.loc[:, ordered]


def write_dataset(frame: pd.DataFrame, path: Path) -> Path:
    """Persist a dataset as CSV, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path
