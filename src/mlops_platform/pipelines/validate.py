"""Stage: validate raw dataset schemas and class balance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from mlops_platform.config import load_params, mapping
from mlops_platform.data.schema import assert_valid
from mlops_platform.logging import configure_logging, get_logger

logger = get_logger(__name__)


def run(params: dict[str, Any]) -> dict[str, object]:
    paths = mapping(params, "paths")
    reports: dict[str, object] = {}
    for name, key, require_target in (
        ("train", "raw_train", True),
        ("test", "raw_test", True),
        ("production", "production_batch", True),
    ):
        frame = pd.read_csv(Path(str(paths[key])))
        report = assert_valid(frame, require_target=require_target)
        reports[name] = {
            "n_rows": report.n_rows,
            "n_fraud": report.n_fraud,
            "fraud_rate": report.fraud_rate,
            "valid": report.is_valid,
        }
        logger.info("Validated %s rows=%s fraud_rate=%.3f", name, report.n_rows, report.fraud_rate)

    output = Path(str(paths["schema_report"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="params.yaml")
    args = parser.parse_args(argv)
    configure_logging()
    run(load_params(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
