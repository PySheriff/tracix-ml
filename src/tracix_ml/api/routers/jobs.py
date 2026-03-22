"""Job management API endpoints."""

from dataclasses import asdict
from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from tracix_ml.jobs import (
    JobConfig,
    JobExecutor,
    JobResult,
    JobStatus,
    JobType,
    get_registry,
)
from tracix_ml.tasks import execute_job_task


def _job_config_to_json(config: JobConfig) -> dict[str, Any]:
    """Convert a JobConfig dataclass to a JSON-serializable dict."""
    d = asdict(config)
    d["job_type"] = config.job_type.value
    if d.get("time_range_start"):
        d["time_range_start"] = d["time_range_start"].isoformat()
    if d.get("time_range_end"):
        d["time_range_end"] = d["time_range_end"].isoformat()
    return d

router = APIRouter()


class JobCreateRequest(BaseModel):
    """Request to create a new ML job."""
    job_type: JobType
    name: str
    description: str = ""
    lookback_hours: int = 24
    time_range_start: datetime | None = None
    time_range_end: datetime | None = None
    filters: dict[str, Any] = Field(default_factory=dict)
    metric_names: list[str] = Field(default_factory=list)
    service_names: list[str] = Field(default_factory=list)
    log_levels: list[str] = Field(default_factory=list)
    model_params: dict[str, Any] = Field(default_factory=dict)
    batch_size: int = 10000
    save_model: bool = True
    write_results: bool = True
    async_execution: bool = True


class JobResponse(BaseModel):
    """Job response."""
    job_id: str
    job_type: str
    status: str
    name: str
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    anomalies_found: int = 0
    patterns_found: int = 0
    records_processed: int = 0
    error_message: str | None = None


class JobDefinitionResponse(BaseModel):
    """Prebuilt job definition response."""
    job_type: str
    name: str
    description: str
    category: str
    tags: list[str]
    default_lookback_hours: int
    default_model_params: dict[str, Any]


@router.get("/prebuilt", response_model=list[JobDefinitionResponse])
async def list_prebuilt_jobs(
    category: str | None = None,
    tag: str | None = None,
) -> list[JobDefinitionResponse]:
    """List all prebuilt OOTB jobs."""
    registry = get_registry()
    tags = [tag] if tag else None
    jobs = registry.list_jobs(category=category, tags=tags)

    return [
        JobDefinitionResponse(
            job_type=j.job_type.value,
            name=j.name,
            description=j.description,
            category=j.category,
            tags=j.tags,
            default_lookback_hours=j.default_config.lookback_hours,
            default_model_params=j.default_config.model_params,
        )
        for j in jobs
    ]


@router.get("/prebuilt/categories")
async def list_job_categories() -> list[str]:
    """List all job categories."""
    registry = get_registry()
    return registry.list_categories()


@router.post("", response_model=JobResponse)
async def create_job(request: Request, body: JobCreateRequest) -> JobResponse:
    """
    Create and execute a new ML job.

    If async_execution is True (default), the job is queued for background
    execution via Celery. Otherwise, it runs synchronously.
    """
    config = JobConfig(
        job_type=body.job_type,
        name=body.name,
        description=body.description,
        lookback_hours=body.lookback_hours,
        time_range_start=body.time_range_start,
        time_range_end=body.time_range_end,
        filters=body.filters,
        metric_names=body.metric_names,
        service_names=body.service_names,
        log_levels=body.log_levels,
        model_params=body.model_params,
        batch_size=body.batch_size,
        save_model=body.save_model,
        write_results=body.write_results,
    )

    if body.async_execution:
        # Queue for Celery execution
        task = execute_job_task.delay(_job_config_to_json(config))

        return JobResponse(
            job_id=task.id,
            job_type=body.job_type.value,
            status=JobStatus.PENDING.value,
            name=body.name,
            created_at=datetime.utcnow(),
        )
    else:
        # Execute synchronously
        backend = request.app.state.backend if hasattr(request.app.state, "backend") else None
        executor = JobExecutor(backend=backend)
        result = await executor.execute(config)

        return JobResponse(
            job_id=result.job_id,
            job_type=result.job_type.value,
            status=result.status.value,
            name=body.name,
            created_at=datetime.utcnow(),
            started_at=result.started_at,
            completed_at=result.completed_at,
            anomalies_found=result.anomalies_found,
            patterns_found=result.patterns_found,
            records_processed=result.records_processed,
            error_message=result.error_message,
        )


@router.post("/prebuilt/{job_type}", response_model=JobResponse)
async def run_prebuilt_job(
    request: Request,
    job_type: JobType,
    lookback_hours: int | None = None,
    filters: dict[str, Any] | None = None,
    metric_names: list[str] | None = None,
    async_execution: bool = True,
) -> JobResponse:
    """
    Run a prebuilt OOTB job with optional overrides.

    Uses default configuration from the job registry, with optional
    parameter overrides.
    """
    registry = get_registry()
    definition = registry.get(job_type)

    if not definition:
        raise HTTPException(status_code=404, detail=f"Job type not found: {job_type}")

    # Start with default config
    config = definition.default_config

    # Apply overrides
    if lookback_hours is not None:
        config.lookback_hours = lookback_hours
    if filters:
        config.filters.update(filters)
    if metric_names:
        config.metric_names = metric_names

    if async_execution:
        task = execute_job_task.delay(_job_config_to_json(config))

        return JobResponse(
            job_id=task.id,
            job_type=job_type.value,
            status=JobStatus.PENDING.value,
            name=config.name,
            created_at=datetime.utcnow(),
        )
    else:
        backend = request.app.state.backend if hasattr(request.app.state, "backend") else None
        executor = JobExecutor(backend=backend)
        result = await executor.execute(config)

        return JobResponse(
            job_id=result.job_id,
            job_type=result.job_type.value,
            status=result.status.value,
            name=config.name,
            created_at=datetime.utcnow(),
            started_at=result.started_at,
            completed_at=result.completed_at,
            anomalies_found=result.anomalies_found,
            patterns_found=result.patterns_found,
            records_processed=result.records_processed,
            error_message=result.error_message,
        )


@router.get("/{job_id}", response_model=JobResponse)
async def get_job_status(job_id: str) -> JobResponse:
    """Get the status of a job by ID."""
    from tracix_ml.tasks import celery_app

    result = celery_app.AsyncResult(job_id)

    if result.state == "PENDING":
        status = JobStatus.PENDING
    elif result.state == "STARTED":
        status = JobStatus.RUNNING
    elif result.state == "SUCCESS":
        status = JobStatus.COMPLETED
    elif result.state == "FAILURE":
        status = JobStatus.FAILED
    else:
        status = JobStatus.PENDING

    job_result = result.result if result.ready() else None

    if job_result and isinstance(job_result, dict):
        return JobResponse(
            job_id=job_id,
            job_type=job_result.get("job_type", "unknown"),
            status=status.value,
            name=job_result.get("name", ""),
            created_at=datetime.utcnow(),
            started_at=job_result.get("started_at"),
            completed_at=job_result.get("completed_at"),
            anomalies_found=job_result.get("anomalies_found", 0),
            patterns_found=job_result.get("patterns_found", 0),
            records_processed=job_result.get("records_processed", 0),
            error_message=job_result.get("error_message"),
        )

    return JobResponse(
        job_id=job_id,
        job_type="unknown",
        status=status.value,
        name="",
        created_at=datetime.utcnow(),
        error_message=str(result.result) if result.failed() else None,
    )


@router.delete("/{job_id}")
async def cancel_job(job_id: str) -> dict[str, str]:
    """Cancel a running or pending job."""
    from tracix_ml.tasks import celery_app

    celery_app.control.revoke(job_id, terminate=True)

    return {"status": "cancelled", "job_id": job_id}
