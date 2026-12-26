"""Tests for PSI and KS drift statistics."""

import numpy as np

from mlops_platform.data.generate import generate_transactions
from mlops_platform.monitoring.drift import (
    compute_drift_report,
    ks_statistic,
    population_stability_index,
)


def test_psi_is_near_zero_for_identical_samples() -> None:
    rng = np.random.default_rng(0)
    sample = rng.normal(size=2000)
    psi = population_stability_index(sample, sample.copy())
    assert psi < 0.02


def test_psi_detects_shifted_distribution() -> None:
    rng = np.random.default_rng(1)
    reference = rng.normal(loc=0.0, scale=1.0, size=2000)
    production = rng.normal(loc=1.5, scale=1.0, size=2000)
    psi = population_stability_index(reference, production)
    assert psi > 0.2


def test_ks_detects_shift() -> None:
    rng = np.random.default_rng(2)
    reference = rng.normal(size=1500)
    production = rng.normal(loc=1.0, size=1500)
    statistic, pvalue = ks_statistic(reference, production)
    assert statistic > 0.2
    assert pvalue < 0.05


def test_drift_report_flags_production_shift() -> None:
    reference = generate_transactions(800, seed=21, drift=False)
    production = generate_transactions(800, seed=22, drift=True)
    report = compute_drift_report(reference, production, psi_threshold=0.2)
    assert report.n_reference == 800
    assert report.max_psi > 0.0
    assert report.dataset_drifted
    assert "amount" in report.drifted_features or "log_amount" in report.drifted_features
