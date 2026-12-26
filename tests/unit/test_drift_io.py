"""Tests for drift report serialization and empty-sample guards."""

from pathlib import Path

import numpy as np

from mlops_platform.data.generate import generate_transactions
from mlops_platform.monitoring.drift import (
    compute_drift_report,
    population_stability_index,
    run_drift_job,
    write_drift_report,
)


def test_psi_rejects_empty_samples() -> None:
    try:
        population_stability_index(np.array([]), np.array([1.0]))
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_write_and_run_drift_job(tmp_path: Path) -> None:
    reference = generate_transactions(120, seed=8)
    production = generate_transactions(120, seed=9)
    ref_path = tmp_path / "reference.csv"
    prod_path = tmp_path / "production.csv"
    out_path = tmp_path / "drift.json"
    reference.to_csv(ref_path, index=False)
    production.to_csv(prod_path, index=False)
    report = run_drift_job(ref_path, prod_path, out_path, 0.2, 0.05)
    assert out_path.exists()
    assert report.n_production == 120
    write_drift_report(report, tmp_path / "copy.json")
    assert (tmp_path / "copy.json").exists()


def test_constant_feature_psi() -> None:
    values = np.ones(100)
    psi = population_stability_index(values, values.copy())
    assert psi >= 0.0


def test_missing_feature_raises() -> None:
    reference = generate_transactions(80, seed=1)
    production = generate_transactions(80, seed=2).drop(columns=["amount"])
    try:
        compute_drift_report(reference, production)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
