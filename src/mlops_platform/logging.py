"""Structured JSON logging for API and pipeline processes."""

from __future__ import annotations

import logging
import sys
from typing import Any

from pythonjsonlogger.json import JsonFormatter


class RequestContextFilter(logging.Filter):
    """Attach request-scoped fields when present on the log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        for field in ("request_id", "path", "method", "status_code", "model_channel"):
            if not hasattr(record, field):
                setattr(record, field, None)
        return True


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging with a JSON formatter."""
    handler = logging.StreamHandler(sys.stdout)
    formatter = JsonFormatter(
        fmt="%(asctime)s %(levelname)s %(name)s %(message)s %(request_id)s %(path)s "
        "%(method)s %(status_code)s %(model_channel)s",
        rename_fields={"asctime": "timestamp", "levelname": "level", "name": "logger"},
    )
    handler.setFormatter(formatter)
    handler.addFilter(RequestContextFilter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())

    logging.getLogger("uvicorn.access").handlers.clear()
    logging.getLogger("uvicorn.access").propagate = True


def get_logger(name: str) -> logging.Logger:
    """Return a named logger."""
    return logging.getLogger(name)


def log_extra(**kwargs: Any) -> dict[str, Any]:
    """Build a logging extra payload."""
    return kwargs
