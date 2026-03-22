"""Job execution engine."""

import traceback
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import structlog

from tracix_ml.backends import DataBackend, TimeRange, create_backend
from tracix_ml.config import settings
from tracix_ml.jobs.types import JobConfig, JobResult, JobStatus, JobType
from tracix_ml.models import (
    DrainLogParser,
    HDBSCANClusterer,
    IsolationForestModel,
    ProphetForecaster,
)

logger = structlog.get_logger()


class JobExecutor:
    """Executes ML jobs against the configured data backend."""

    def __init__(self, backend: DataBackend | None = None):
        """
        Initialize job executor.

        Args:
            backend: Data backend to use. If None, creates from settings.
        """
        self._backend = backend
        self._model_cache_dir = settings.ml_model_cache_dir

    async def _get_backend(self) -> DataBackend:
        """Get or create the data backend."""
        if self._backend is None:
            self._backend = create_backend()
            await self._backend.connect()
        return self._backend

    def _get_time_range(self, config: JobConfig) -> TimeRange:
        """Get time range from config."""
        if config.time_range_start and config.time_range_end:
            return TimeRange(start=config.time_range_start, end=config.time_range_end)

        end = datetime.now(timezone.utc)
        start = end - timedelta(hours=config.lookback_hours)
        return TimeRange(start=start, end=end)

    async def execute(self, config: JobConfig) -> JobResult:
        """
        Execute an ML job.

        Args:
            config: Job configuration

        Returns:
            JobResult with execution details
        """
        job_id = str(uuid.uuid4())
        started_at = datetime.now(timezone.utc)

        logger.info(
            "Starting ML job",
            job_id=job_id,
            job_type=config.job_type.value,
            name=config.name,
        )

        try:
            # Route to appropriate executor
            if config.job_type == JobType.LOG_PATTERN_ANALYSIS:
                result = await self._execute_log_pattern_analysis(job_id, config)
            elif config.job_type == JobType.LOG_CATEGORIZATION:
                result = await self._execute_log_categorization(job_id, config)
            elif config.job_type == JobType.LOG_ANOMALY_DETECTION:
                result = await self._execute_log_anomaly_detection(job_id, config)
            elif config.job_type == JobType.NEW_PATTERN_DETECTION:
                result = await self._execute_new_pattern_detection(job_id, config)
            elif config.job_type == JobType.METRIC_ANOMALY_DETECTION:
                result = await self._execute_metric_anomaly_detection(job_id, config)
            elif config.job_type == JobType.METRIC_FORECASTING:
                result = await self._execute_metric_forecasting(job_id, config)
            elif config.job_type == JobType.METRIC_BASELINE:
                result = await self._execute_metric_baseline(job_id, config)
            elif config.job_type == JobType.TRACE_LATENCY_ANOMALY:
                result = await self._execute_trace_latency_anomaly(job_id, config)
            else:
                raise ValueError(f"Unsupported job type: {config.job_type}")

            result.started_at = started_at
            result.completed_at = datetime.now(timezone.utc)

            logger.info(
                "ML job completed",
                job_id=job_id,
                status=result.status.value,
                anomalies=result.anomalies_found,
                patterns=result.patterns_found,
                duration_seconds=(result.completed_at - started_at).total_seconds(),
            )

            return result

        except Exception as e:
            logger.error(
                "ML job failed",
                job_id=job_id,
                error=str(e),
                traceback=traceback.format_exc(),
            )

            return JobResult(
                job_id=job_id,
                job_type=config.job_type,
                status=JobStatus.FAILED,
                started_at=started_at,
                completed_at=datetime.now(timezone.utc),
                error_message=str(e),
                error_traceback=traceback.format_exc(),
            )

    async def _execute_log_pattern_analysis(
        self, job_id: str, config: JobConfig
    ) -> JobResult:
        """Execute log pattern analysis using Drain."""
        backend = await self._get_backend()
        time_range = self._get_time_range(config)

        # Query logs
        query_result = await backend.query_logs(
            time_range=time_range,
            filters=config.filters,
            limit=config.batch_size,
        )

        if query_result.data.empty:
            return JobResult(
                job_id=job_id,
                job_type=config.job_type,
                status=JobStatus.COMPLETED,
                started_at=datetime.now(timezone.utc),
                records_processed=0,
            )

        # Run Drain parser
        parser = DrainLogParser(**config.model_params)
        patterns = parser.analyze_logs(query_result.data)

        # Save model if requested
        model_path = None
        if config.save_model:
            model_path = f"{self._model_cache_dir}/{job_id}_drain.pkl"
            parser.save(model_path)

        # Write patterns to backend
        results_written = 0
        if config.write_results and patterns:
            patterns_df = pd.DataFrame([
                {
                    "pattern_id": p.pattern_id,
                    "pattern_template": p.pattern_template,
                    "count": p.count,
                    "first_seen": p.first_seen,
                    "last_seen": p.last_seen,
                    "parameters": ",".join(p.parameters),
                    "cluster_id": p.cluster_id,
                }
                for p in patterns
            ])
            results_written = await backend.write_patterns(patterns_df, job_id)

        return JobResult(
            job_id=job_id,
            job_type=config.job_type,
            status=JobStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
            patterns_found=len(patterns),
            records_processed=len(query_result.data),
            model_path=model_path,
            results_written=results_written,
            metadata={
                "top_patterns": [
                    {"template": p.pattern_template, "count": p.count}
                    for p in patterns[:10]
                ]
            },
        )

    async def _execute_log_categorization(
        self, job_id: str, config: JobConfig
    ) -> JobResult:
        """Execute log categorization using HDBSCAN."""
        backend = await self._get_backend()
        time_range = self._get_time_range(config)

        query_result = await backend.query_logs(
            time_range=time_range,
            filters=config.filters,
            limit=config.batch_size,
        )

        if query_result.data.empty:
            return JobResult(
                job_id=job_id,
                job_type=config.job_type,
                status=JobStatus.COMPLETED,
                started_at=datetime.now(timezone.utc),
                records_processed=0,
            )

        # Run HDBSCAN clustering
        clusterer = HDBSCANClusterer(**config.model_params)
        patterns = clusterer.analyze_logs(query_result.data)

        model_path = None
        if config.save_model:
            model_path = f"{self._model_cache_dir}/{job_id}_hdbscan.pkl"
            clusterer.save(model_path)

        results_written = 0
        if config.write_results and patterns:
            patterns_df = pd.DataFrame([
                {
                    "pattern_id": p.pattern_id,
                    "pattern_template": p.pattern_template,
                    "count": p.count,
                    "first_seen": p.first_seen,
                    "last_seen": p.last_seen,
                    "cluster_id": p.cluster_id,
                }
                for p in patterns
            ])
            results_written = await backend.write_patterns(patterns_df, job_id)

        return JobResult(
            job_id=job_id,
            job_type=config.job_type,
            status=JobStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
            patterns_found=len(patterns),
            records_processed=len(query_result.data),
            model_path=model_path,
            results_written=results_written,
        )

    async def _execute_log_anomaly_detection(
        self, job_id: str, config: JobConfig
    ) -> JobResult:
        """Detect anomalous logs using HDBSCAN noise detection."""
        backend = await self._get_backend()
        time_range = self._get_time_range(config)

        query_result = await backend.query_logs(
            time_range=time_range,
            filters=config.filters,
            limit=config.batch_size,
        )

        if query_result.data.empty:
            return JobResult(
                job_id=job_id,
                job_type=config.job_type,
                status=JobStatus.COMPLETED,
                started_at=datetime.now(timezone.utc),
                records_processed=0,
            )

        # Train and detect outliers
        clusterer = HDBSCANClusterer(**config.model_params)
        clusterer.fit(query_result.data)
        outliers = clusterer.get_outliers(query_result.data)

        # Convert outliers to anomaly records
        anomalies_df = outliers.copy()
        anomalies_df["anomaly_type"] = "log_outlier"
        anomalies_df["severity"] = "medium"

        results_written = 0
        if config.write_results and not anomalies_df.empty:
            results_written = await backend.write_anomalies(anomalies_df, job_id)

        return JobResult(
            job_id=job_id,
            job_type=config.job_type,
            status=JobStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
            anomalies_found=len(outliers),
            records_processed=len(query_result.data),
            results_written=results_written,
        )

    async def _execute_new_pattern_detection(
        self, job_id: str, config: JobConfig
    ) -> JobResult:
        """Detect new log patterns not seen in baseline."""
        backend = await self._get_backend()
        time_range = self._get_time_range(config)

        # Load existing model if specified
        baseline_model_path = config.model_params.get("baseline_model_path")
        if not baseline_model_path:
            return JobResult(
                job_id=job_id,
                job_type=config.job_type,
                status=JobStatus.FAILED,
                started_at=datetime.now(timezone.utc),
                error_message="baseline_model_path required in model_params",
            )

        parser = DrainLogParser()
        parser.load(baseline_model_path)

        query_result = await backend.query_logs(
            time_range=time_range,
            filters=config.filters,
            limit=config.batch_size,
        )

        if query_result.data.empty:
            return JobResult(
                job_id=job_id,
                job_type=config.job_type,
                status=JobStatus.COMPLETED,
                started_at=datetime.now(timezone.utc),
                records_processed=0,
            )

        new_patterns = parser.get_new_patterns(query_result.data)

        results_written = 0
        if config.write_results and new_patterns:
            patterns_df = pd.DataFrame([
                {
                    "pattern_id": p.pattern_id,
                    "pattern_template": p.pattern_template,
                    "count": p.count,
                    "first_seen": p.first_seen,
                    "last_seen": p.last_seen,
                    "is_new": True,
                }
                for p in new_patterns
            ])
            results_written = await backend.write_patterns(patterns_df, job_id)

        return JobResult(
            job_id=job_id,
            job_type=config.job_type,
            status=JobStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
            patterns_found=len(new_patterns),
            records_processed=len(query_result.data),
            results_written=results_written,
        )

    async def _execute_metric_anomaly_detection(
        self, job_id: str, config: JobConfig
    ) -> JobResult:
        """Detect anomalies in metric data using Isolation Forest."""
        backend = await self._get_backend()
        time_range = self._get_time_range(config)

        query_result = await backend.query_metrics(
            metric_names=config.metric_names,
            time_range=time_range,
            filters=config.filters,
            limit=config.batch_size,
        )

        if query_result.data.empty:
            return JobResult(
                job_id=job_id,
                job_type=config.job_type,
                status=JobStatus.COMPLETED,
                started_at=datetime.now(timezone.utc),
                records_processed=0,
            )

        # Run Isolation Forest
        model = IsolationForestModel(**config.model_params)
        model.fit(query_result.data)
        anomalies = model.detect_anomalies(query_result.data)

        model_path = None
        if config.save_model:
            model_path = f"{self._model_cache_dir}/{job_id}_iforest.pkl"
            model.save(model_path)

        results_written = 0
        if config.write_results and anomalies:
            anomalies_df = pd.DataFrame([
                {
                    "timestamp": a.timestamp,
                    "entity_id": a.entity_id,
                    "entity_type": a.entity_type,
                    "metric_name": a.metric_name,
                    "value": a.value,
                    "anomaly_score": a.anomaly_score,
                    "severity": a.severity,
                }
                for a in anomalies
            ])
            results_written = await backend.write_anomalies(anomalies_df, job_id)

        return JobResult(
            job_id=job_id,
            job_type=config.job_type,
            status=JobStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
            anomalies_found=len(anomalies),
            records_processed=len(query_result.data),
            model_path=model_path,
            results_written=results_written,
        )

    async def _execute_metric_forecasting(
        self, job_id: str, config: JobConfig
    ) -> JobResult:
        """Forecast metrics and detect anomalies using Prophet."""
        backend = await self._get_backend()
        time_range = self._get_time_range(config)

        query_result = await backend.query_metrics(
            metric_names=config.metric_names,
            time_range=time_range,
            filters=config.filters,
            limit=config.batch_size,
        )

        if query_result.data.empty:
            return JobResult(
                job_id=job_id,
                job_type=config.job_type,
                status=JobStatus.COMPLETED,
                started_at=datetime.now(timezone.utc),
                records_processed=0,
            )

        # Run Prophet
        forecaster = ProphetForecaster(**config.model_params)
        forecaster.fit(query_result.data)
        anomalies = forecaster.detect_anomalies(query_result.data)

        model_path = None
        if config.save_model:
            model_path = f"{self._model_cache_dir}/{job_id}_prophet.pkl"
            forecaster.save(model_path)

        results_written = 0
        if config.write_results and anomalies:
            anomalies_df = pd.DataFrame([
                {
                    "timestamp": a.timestamp,
                    "entity_id": a.entity_id,
                    "metric_name": a.metric_name,
                    "value": a.value,
                    "anomaly_score": a.anomaly_score,
                    "severity": a.severity,
                    "expected": a.context.get("expected"),
                    "lower_bound": a.context.get("lower_bound"),
                    "upper_bound": a.context.get("upper_bound"),
                }
                for a in anomalies
            ])
            results_written = await backend.write_anomalies(anomalies_df, job_id)

        return JobResult(
            job_id=job_id,
            job_type=config.job_type,
            status=JobStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
            anomalies_found=len(anomalies),
            records_processed=len(query_result.data),
            model_path=model_path,
            results_written=results_written,
        )

    async def _execute_metric_baseline(
        self, job_id: str, config: JobConfig
    ) -> JobResult:
        """Create baseline models for metrics."""
        backend = await self._get_backend()
        time_range = self._get_time_range(config)

        query_result = await backend.query_metrics(
            metric_names=config.metric_names,
            time_range=time_range,
            filters=config.filters,
            limit=config.batch_size,
        )

        if query_result.data.empty:
            return JobResult(
                job_id=job_id,
                job_type=config.job_type,
                status=JobStatus.COMPLETED,
                started_at=datetime.now(timezone.utc),
                records_processed=0,
            )

        # Train baseline models
        iforest = IsolationForestModel(**config.model_params)
        iforest.fit(query_result.data)

        model_path = f"{self._model_cache_dir}/{job_id}_baseline.pkl"
        iforest.save(model_path)

        return JobResult(
            job_id=job_id,
            job_type=config.job_type,
            status=JobStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
            records_processed=len(query_result.data),
            model_path=model_path,
            metadata={
                "metrics": config.metric_names,
                "lookback_hours": config.lookback_hours,
            },
        )

    async def _execute_trace_latency_anomaly(
        self, job_id: str, config: JobConfig
    ) -> JobResult:
        """Detect latency anomalies in traces."""
        backend = await self._get_backend()
        time_range = self._get_time_range(config)

        query_result = await backend.query_traces(
            time_range=time_range,
            service_names=config.service_names,
            filters=config.filters,
            limit=config.batch_size,
        )

        if query_result.data.empty:
            return JobResult(
                job_id=job_id,
                job_type=config.job_type,
                status=JobStatus.COMPLETED,
                started_at=datetime.now(timezone.utc),
                records_processed=0,
            )

        # Prepare latency data
        trace_data = query_result.data.copy()
        if "duration_ns" in trace_data.columns:
            trace_data["value"] = trace_data["duration_ns"] / 1_000_000  # Convert to ms

        model = IsolationForestModel(
            feature_columns=["value"],
            **config.model_params,
        )
        model.fit(trace_data)
        anomalies = model.detect_anomalies(trace_data)

        model_path = None
        if config.save_model:
            model_path = f"{self._model_cache_dir}/{job_id}_trace_latency.pkl"
            model.save(model_path)

        results_written = 0
        if config.write_results and anomalies:
            anomalies_df = pd.DataFrame([
                {
                    "timestamp": a.timestamp,
                    "trace_id": a.context.get("trace_id"),
                    "service_name": a.context.get("service_name"),
                    "operation_name": a.context.get("operation_name"),
                    "latency_ms": a.value,
                    "anomaly_score": a.anomaly_score,
                    "severity": a.severity,
                }
                for a in anomalies
            ])
            results_written = await backend.write_anomalies(anomalies_df, job_id)

        return JobResult(
            job_id=job_id,
            job_type=config.job_type,
            status=JobStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
            anomalies_found=len(anomalies),
            records_processed=len(query_result.data),
            model_path=model_path,
            results_written=results_written,
        )
