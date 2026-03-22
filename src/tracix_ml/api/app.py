"""FastAPI application factory."""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from tracix_ml.api.routers import health, jobs
from tracix_ml.backends import create_backend
from tracix_ml.config import settings

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager."""
    # Startup
    logger.info(
        "Starting Tracix ML service",
        environment=settings.environment,
        backend_type=settings.backend_type.value,
    )

    # Initialize backend connection
    backend = create_backend()
    try:
        await backend.connect()
        app.state.backend = backend
        logger.info("Backend connected")
    except Exception as e:
        logger.error("Failed to connect to backend", error=str(e))
        # Continue startup, will fail on first request

    yield

    # Shutdown
    logger.info("Shutting down Tracix ML service")
    if hasattr(app.state, "backend"):
        await app.state.backend.disconnect()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Tracix ML",
        description="Anomaly detection and log analysis service for Tracix observability platform",
        version="0.1.0",
        docs_url="/docs" if settings.debug else None,
        redoc_url="/redoc" if settings.debug else None,
        lifespan=lifespan,
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.debug else [],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routers
    app.include_router(health.router, prefix="/health", tags=["health"])
    app.include_router(jobs.router, prefix="/api/v1/jobs", tags=["jobs"])

    # OpenTelemetry instrumentation
    FastAPIInstrumentor.instrument_app(app)

    return app


# Application instance for uvicorn
app = create_app()
