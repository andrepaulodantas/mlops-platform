"""Population Stability Index and Kolmogorov-Smirnov drift statistics."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from mlops_platform.config import load_params
from mlops_platform.constants import MODEL_FEATURE_COLUMNS
from mlops_platform.data.features import engineer_features
from mlops_platform.logging import configure_logging, get_logger

logger = get_logger(__name__)

EPSILON = 1e-6


@dataclass(frozen=True)
class FeatureDrift:
    """Drift statistics for a single feature."""

    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    drifted: bool


@dataclass
class DriftReport:
    """Batch drift report comparing production samples to a reference set."""

    n_reference: int
    n_production: int
    psi_threshold: float
    ks_pvalue_threshold: float
    features: list[FeatureDrift]
    drifted_features: list[str]
    max_psi: float
    dataset_drifted: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["features"] = [asdict(item) for item in self.features]
        return payload


def _psi_bins(reference: np.ndarray, n_bins: int) -> np.ndarray:
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if len(edges) < 3:
        minimum = float(np.min(reference))
        maximum = float(np.max(reference))
        if minimum == maximum:
            maximum = minimum + 1.0
        edges = np.linspace(minimum, maximum, n_bins + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def population_stability_index(
    reference: np.ndarray,
    production: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute PSI between a reference and production sample."""
    if len(reference) == 0 or len(production) == 0:
        raise ValueError("PSI requires non-empty reference and production samples")
    edges = _psi_bins(reference, n_bins)
    ref_counts, _ = np.histogram(reference, bins=edges)
    prod_counts, _ = np.histogram(production, bins=edges)
    ref_total = float(np.asarray(ref_counts, dtype=np.float64).sum())
    prod_total = float(np.asarray(prod_counts, dtype=np.float64).sum())
    ref_pct = np.clip(np.asarray(ref_counts, dtype=np.float64) / max(ref_total, 1.0), EPSILON, None)
    prod_pct = np.clip(
        np.asarray(prod_counts, dtype=np.float64) / max(prod_total, 1.0),
        EPSILON,
        None,
    )
    psi = float(np.sum((prod_pct - ref_pct) * np.log(prod_pct / ref_pct)))
    return psi


def ks_statistic(reference: np.ndarray, production: np.ndarray) -> tuple[float, float]:
    """Return the two-sample KS statistic and p-value."""
    result = ks_2samp(reference, production, alternative="two-sided", method="auto")
    return float(result.statistic), float(result.pvalue)


def compute_drift_report(
    reference: pd.DataFrame,
    production: pd.DataFrame,
    psi_threshold: float = 0.20,
    ks_pvalue_threshold: float = 0.05,
    n_bins: int = 10,
    feature_columns: tuple[str, ...] = MODEL_FEATURE_COLUMNS,
) -> DriftReport:
    """Compare production features against a reference distribution."""
    ref_features = (
        engineer_features(reference) if "log_amount" not in reference.columns else reference
    )
    prod_features = (
        engineer_features(production) if "log_amount" not in production.columns else production
    )

    feature_reports: list[FeatureDrift] = []
    for column in feature_columns:
        if column not in ref_features.columns or column not in prod_features.columns:
            raise ValueError(f"Feature '{column}' missing from reference or production batch")
        ref_values = ref_features[column].astype(float).to_numpy()
        prod_values = prod_features[column].astype(float).to_numpy()
        psi = population_stability_index(ref_values, prod_values, n_bins=n_bins)
        statistic, pvalue = ks_statistic(ref_values, prod_values)
        drifted = psi >= psi_threshold or pvalue < ks_pvalue_threshold
        feature_reports.append(
            FeatureDrift(
                feature=column,
                psi=psi,
                ks_statistic=statistic,
                ks_pvalue=pvalue,
                drifted=drifted,
            )
        )

    drifted_features = [item.feature for item in feature_reports if item.drifted]
    max_psi = max((item.psi for item in feature_reports), default=0.0)
    return DriftReport(
        n_reference=len(ref_features),
        n_production=len(prod_features),
        psi_threshold=psi_threshold,
        ks_pvalue_threshold=ks_pvalue_threshold,
        features=feature_reports,
        drifted_features=drifted_features,
        max_psi=max_psi,
        dataset_drifted=bool(drifted_features),
    )


def write_drift_report(report: DriftReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return path


def run_drift_job(
    reference_path: Path,
    production_path: Path,
    output_path: Path,
    psi_threshold: float,
    ks_pvalue_threshold: float,
) -> DriftReport:
    reference = (
        pd.read_parquet(reference_path)
        if reference_path.suffix == ".parquet"
        else pd.read_csv(reference_path)
    )
    production = (
        pd.read_parquet(production_path)
        if production_path.suffix == ".parquet"
        else pd.read_csv(production_path)
    )
    report = compute_drift_report(
        reference,
        production,
        psi_threshold=psi_threshold,
        ks_pvalue_threshold=ks_pvalue_threshold,
    )
    write_drift_report(report, output_path)
    logger.info(
        "Drift job complete: max_psi=%.4f drifted=%s features=%s",
        report.max_psi,
        report.dataset_drifted,
        report.drifted_features,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute PSI/KS drift report")
    parser.add_argument("--config", default="params.yaml")
    parser.add_argument("--reference", default=None)
    parser.add_argument("--production", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    configure_logging()
    params = load_params(args.config)
    drift_params = params["drift"]
    paths = params["paths"]
    reference = Path(args.reference or paths["reference_features"])
    production = Path(args.production or paths["production_batch"])
    output = Path(args.output or paths["drift_report"])
    run_drift_job(
        reference_path=reference,
        production_path=production,
        output_path=output,
        psi_threshold=float(drift_params["psi_threshold"]),
        ks_pvalue_threshold=float(drift_params["ks_pvalue_threshold"]),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
