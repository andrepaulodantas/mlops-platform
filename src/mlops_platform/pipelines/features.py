"""Stage: engineer model features for train, test, and production batches."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from mlops_platform.config import load_params, mapping
from mlops_platform.constants import ID_COLUMN, TARGET_COLUMN
from mlops_platform.data.features import engineer_features
from mlops_platform.logging import configure_logging, get_logger

logger = get_logger(__name__)


def _write_features(source: Path, destination: Path, keep_target: bool) -> int:
    frame = pd.read_csv(source)
    engineered = engineer_features(frame)
    columns = [ID_COLUMN, *[column for column in engineered.columns if column != ID_COLUMN]]
    if not keep_target and TARGET_COLUMN in columns:
        columns.remove(TARGET_COLUMN)
    destination.parent.mkdir(parents=True, exist_ok=True)
    engineered.loc[:, columns].to_parquet(destination, index=False)
    return len(engineered)


def run(params: dict[str, Any]) -> dict[str, int]:
    paths = mapping(params, "paths")
    counts = {
        "train": _write_features(
            Path(str(paths["raw_train"])),
            Path(str(paths["features_train"])),
            True,
        ),
        "test": _write_features(
            Path(str(paths["raw_test"])),
            Path(str(paths["features_test"])),
            True,
        ),
        "production": _write_features(
            Path(str(paths["production_batch"])),
            Path(str(paths["features_production"])),
            True,
        ),
    }
    logger.info("Wrote engineered features: %s", counts)
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="params.yaml")
    args = parser.parse_args(argv)
    configure_logging()
    run(load_params(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
