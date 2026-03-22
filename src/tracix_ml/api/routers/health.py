"""Health check endpoints."""

from fastapi import APIRouter, Request
from pydantic import BaseModel

from tracix_ml.config import settings

router = APIRouter()


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    service: str
    version: str
    backend_type: str
    backend_healthy: bool


@router.get("", response_model=HealthResponse)
@router.get("/", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    """Check service health."""
    backend_healthy = False

    if hasattr(request.app.state, "backend"):
        backend_healthy = await request.app.state.backend.health_check()

    return HealthResponse(
        status="healthy" if backend_healthy else "degraded",
        service=settings.service_name,
        version="0.1.0",
        backend_type=settings.backend_type.value,
        backend_healthy=backend_healthy,
    )


@router.get("/ready")
async def readiness_check(request: Request) -> dict[str, str]:
    """Kubernetes readiness probe."""
    if hasattr(request.app.state, "backend"):
        if await request.app.state.backend.health_check():
            return {"status": "ready"}

    return {"status": "not ready"}


@router.get("/live")
async def liveness_check() -> dict[str, str]:
    """Kubernetes liveness probe."""
    return {"status": "alive"}
