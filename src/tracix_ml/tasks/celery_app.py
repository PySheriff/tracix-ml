"""Celery application configuration."""

from celery import Celery

from tracix_ml.config import settings

celery_app = Celery(
    "tracix_ml",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["tracix_ml.tasks.job_tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=settings.job_timeout_seconds,
    task_soft_time_limit=settings.job_timeout_seconds - 60,
    result_expires=settings.job_result_ttl_seconds,
    worker_prefetch_multiplier=1,
    worker_concurrency=2,
)
