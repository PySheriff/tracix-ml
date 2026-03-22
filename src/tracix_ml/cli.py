"""Command-line interface for Tracix ML."""

import argparse
import asyncio
import sys

import structlog
import uvicorn

from tracix_ml.config import settings

logger = structlog.get_logger()


def main():
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        description="Tracix ML - Anomaly detection and log analysis service"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Server command
    server_parser = subparsers.add_parser("server", help="Start the API server")
    server_parser.add_argument(
        "--host", default=settings.host, help="Host to bind to"
    )
    server_parser.add_argument(
        "--port", type=int, default=settings.port, help="Port to bind to"
    )
    server_parser.add_argument(
        "--workers", type=int, default=settings.workers, help="Number of workers"
    )
    server_parser.add_argument(
        "--reload", action="store_true", help="Enable auto-reload for development"
    )

    # Worker command
    worker_parser = subparsers.add_parser("worker", help="Start a Celery worker")
    worker_parser.add_argument(
        "--concurrency", type=int, default=2, help="Number of concurrent tasks"
    )
    worker_parser.add_argument(
        "--loglevel", default="info", help="Log level"
    )

    # Run job command
    run_parser = subparsers.add_parser("run", help="Run a job directly")
    run_parser.add_argument("job_type", help="Type of job to run")
    run_parser.add_argument(
        "--lookback-hours", type=int, default=24, help="Hours of data to analyze"
    )
    run_parser.add_argument(
        "--filters", type=str, help="JSON filters for data selection"
    )
    run_parser.add_argument(
        "--metrics", type=str, help="Comma-separated metric names"
    )

    # List jobs command
    subparsers.add_parser("list-jobs", help="List available prebuilt jobs")

    args = parser.parse_args()

    if args.command == "server":
        run_server(args)
    elif args.command == "worker":
        run_worker(args)
    elif args.command == "run":
        run_job(args)
    elif args.command == "list-jobs":
        list_jobs()
    else:
        parser.print_help()
        sys.exit(1)


def run_server(args):
    """Start the FastAPI server."""
    logger.info(
        "Starting Tracix ML API server",
        host=args.host,
        port=args.port,
        workers=args.workers,
    )

    uvicorn.run(
        "tracix_ml.api.app:app",
        host=args.host,
        port=args.port,
        workers=args.workers if not args.reload else 1,
        reload=args.reload,
        log_level=settings.log_level.value,
    )


def run_worker(args):
    """Start a Celery worker."""
    from tracix_ml.tasks import celery_app

    logger.info(
        "Starting Celery worker",
        concurrency=args.concurrency,
        loglevel=args.loglevel,
    )

    celery_app.worker_main([
        "worker",
        f"--concurrency={args.concurrency}",
        f"--loglevel={args.loglevel}",
    ])


def run_job(args):
    """Run a job directly from the command line."""
    import json

    from tracix_ml.jobs import JobConfig, JobExecutor, JobType

    logger.info("Running job", job_type=args.job_type)

    try:
        job_type = JobType(args.job_type)
    except ValueError:
        print(f"Unknown job type: {args.job_type}")
        print("Available job types:")
        for jt in JobType:
            print(f"  - {jt.value}")
        sys.exit(1)

    filters = {}
    if args.filters:
        filters = json.loads(args.filters)

    metric_names = []
    if args.metrics:
        metric_names = [m.strip() for m in args.metrics.split(",")]

    config = JobConfig(
        job_type=job_type,
        name=f"CLI: {job_type.value}",
        lookback_hours=args.lookback_hours,
        filters=filters,
        metric_names=metric_names,
    )

    executor = JobExecutor()
    result = asyncio.run(executor.execute(config))

    print(f"\nJob completed: {result.status.value}")
    print(f"  Records processed: {result.records_processed}")
    print(f"  Anomalies found: {result.anomalies_found}")
    print(f"  Patterns found: {result.patterns_found}")
    if result.error_message:
        print(f"  Error: {result.error_message}")


def list_jobs():
    """List all available prebuilt jobs."""
    from tracix_ml.jobs import get_registry

    registry = get_registry()

    print("\nAvailable Prebuilt Jobs:")
    print("=" * 60)

    for category in sorted(registry.list_categories()):
        print(f"\n{category.upper()}")
        print("-" * 40)

        jobs = registry.list_jobs(category=category)
        for job in jobs:
            print(f"\n  {job.job_type.value}")
            print(f"    Name: {job.name}")
            print(f"    Description: {job.description[:80]}...")
            print(f"    Tags: {', '.join(job.tags)}")
            print(f"    Default lookback: {job.default_config.lookback_hours}h")


if __name__ == "__main__":
    main()
