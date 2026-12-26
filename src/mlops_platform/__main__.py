"""Allow `python -m mlops_platform` to dispatch the CLI."""

from mlops_platform.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
