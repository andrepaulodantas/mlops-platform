"""Command-line entrypoints for training, serving, and drift jobs."""

from __future__ import annotations

import argparse

import uvicorn

from mlops_platform.config import get_settings
from mlops_platform.logging import configure_logging
from mlops_platform.monitoring.drift import main as drift_main
from mlops_platform.pipelines.run import run_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mlops-platform")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Run the training pipeline")
    train_parser.add_argument("--config", default="params.yaml")

    serve_parser = subparsers.add_parser("serve", help="Start the inference API")
    serve_parser.add_argument("--host", default=None)
    serve_parser.add_argument("--port", type=int, default=None)

    drift_parser = subparsers.add_parser("drift", help="Run a drift detection job")
    drift_parser.add_argument("--config", default="params.yaml")

    args = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)

    if args.command == "train":
        return run_pipeline(args.config)
    if args.command == "serve":
        uvicorn.run(
            "mlops_platform.api.app:app",
            host=args.host or settings.host,
            port=args.port or settings.port,
            factory=False,
        )
        return 0
    if args.command == "drift":
        return drift_main(["--config", args.config])
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
