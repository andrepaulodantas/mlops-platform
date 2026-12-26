"""FastAPI application factory and process entrypoint."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from mlops_platform.api.metrics import IN_FLIGHT, REQUEST_COUNT, REQUEST_LATENCY, set_model_version
from mlops_platform.api.routes import router
from mlops_platform.config import get_settings
from mlops_platform.logging import configure_logging, get_logger
from mlops_platform.models.registry import ModelRegistry
from mlops_platform.monitoring.feature_buffer import FeatureBuffer

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    registry = ModelRegistry(settings)
    try:
        registry.load()
        for channel in registry.available_channels():
            loaded = registry.get(channel)
            set_model_version(channel, loaded.metadata.model_version, loaded.source)
    except Exception as exc:
        logger.error("Model registry failed to load: %s", exc)
    app.state.settings = settings
    app.state.registry = registry
    app.state.feature_buffer = FeatureBuffer(settings.prediction_buffer_size)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title="MLOps Fraud Risk Scoring API",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.include_router(router)

    @application.middleware("http")
    async def observe_requests(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        request.state.request_id = request_id
        IN_FLIGHT.inc()
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["x-request-id"] = request_id
            return response
        except Exception:
            logger.exception("Unhandled request error", extra={"request_id": request_id})
            return JSONResponse(status_code=500, content={"detail": "internal_server_error"})
        finally:
            elapsed = time.perf_counter() - started
            path = request.url.path
            REQUEST_LATENCY.labels(method=request.method, path=path).observe(elapsed)
            REQUEST_COUNT.labels(
                method=request.method,
                path=path,
                status=str(status_code),
            ).inc()
            IN_FLIGHT.dec()
            logger.info(
                "request completed",
                extra={
                    "request_id": request_id,
                    "path": path,
                    "method": request.method,
                    "status_code": status_code,
                },
            )

    application.state.settings = settings
    return application


app = create_app()
