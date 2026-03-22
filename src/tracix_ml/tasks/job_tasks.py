"""Celery tasks for ML job execution."""

import asyncio
from typing import Any

import structlog

from tracix_ml.jobs import JobConfig, JobExecutor, JobType
from tracix_ml.tasks.celery_app import celery_app

logger = structlog.get_logger()


@celery_app.task(bind=True, name="tracix_ml.execute_job")
def execute_job_task(self, config_dict: dict[str, Any]) -> dict[str, Any]:
    """
    Execute an ML job asynchronously.

    Args:
        config_dict: Job configuration as dictionary

    Returns:
        Job result as dictionary
    """
    logger.info(
        "Starting async job execution",
        task_id=self.request.id,
        job_type=config_dict.get("job_type"),
    )

    # Reconstruct config
    config_dict["job_type"] = JobType(config_dict["job_type"])
    config = JobConfig(**config_dict)

    # Execute job
    executor = JobExecutor()
    result = asyncio.run(executor.execute(config))

    # Convert result to dict for serialization
    return {
        "job_id": result.job_id,
        "job_type": result.job_type.value,
        "status": result.status.value,
        "started_at": result.started_at.isoformat() if result.started_at else None,
        "completed_at": result.completed_at.isoformat() if result.completed_at else None,
        "anomalies_found": result.anomalies_found,
        "patterns_found": result.patterns_found,
        "records_processed": result.records_processed,
        "model_path": result.model_path,
        "results_written": result.results_written,
        "error_message": result.error_message,
        "metadata": result.metadata,
    }


@celery_app.task(name="tracix_ml.scheduled_job")
def scheduled_job_task(job_type: str, config_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Execute a scheduled prebuilt job.

    Args:
        job_type: Type of job to run
        config_overrides: Optional configuration overrides

    Returns:
        Job result as dictionary
    """
    from tracix_ml.jobs import get_registry

    registry = get_registry()
    definition = registry.get(JobType(job_type))

    if not definition:
        raise ValueError(f"Unknown job type: {job_type}")

    config = definition.default_config
    if config_overrides:
        for key, value in config_overrides.items():
            if hasattr(config, key):
                setattr(config, key, value)

    executor = JobExecutor()
    result = asyncio.run(executor.execute(config))

    return {
        "job_id": result.job_id,
        "job_type": result.job_type.value,
        "status": result.status.value,
        "anomalies_found": result.anomalies_found,
        "patterns_found": result.patterns_found,
        "records_processed": result.records_processed,
    }
