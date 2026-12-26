"""Stage: generate deterministic raw transaction datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from mlops_platform.config import load_params, mapping
from mlops_platform.data.generate import generate_transactions, write_dataset
from mlops_platform.logging import configure_logging, get_logger

logger = get_logger(__name__)


def run(params: dict[str, Any]) -> dict[str, Path]:
    data_params = mapping(params, "data")
    paths = mapping(params, "paths")
    seed = int(data_params["seed"])
    n_train = int(data_params["n_train"])
    n_test = int(data_params["n_test"])
    n_production = int(data_params["n_production"])
    fraud_rate = float(data_params["fraud_rate_target"])

    train = generate_transactions(n_train, seed=seed, fraud_rate_target=fraud_rate)
    test = generate_transactions(n_test, seed=seed + 1, fraud_rate_target=fraud_rate)
    production = generate_transactions(
        n_production,
        seed=seed + 2,
        fraud_rate_target=fraud_rate,
        drift=bool(data_params.get("production_drift", False)),
    )

    outputs = {
        "train": write_dataset(train, Path(str(paths["raw_train"]))),
        "test": write_dataset(test, Path(str(paths["raw_test"]))),
        "production": write_dataset(production, Path(str(paths["production_batch"]))),
    }
    logger.info(
        "Generated datasets train=%s test=%s production=%s",
        len(train),
        len(test),
        len(production),
    )
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="params.yaml")
    args = parser.parse_args(argv)
    configure_logging()
    run(load_params(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
