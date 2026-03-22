"""Tests for the JobExecutor."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest

from tracix_ml.backends.base import QueryResult
from tracix_ml.jobs.executor import JobExecutor
from tracix_ml.jobs.types import JobConfig, JobType, JobStatus


@pytest.fixture
def mock_backend():
    backend = AsyncMock()
    backend.connect = AsyncMock()
    backend.disconnect = AsyncMock()
    backend.health_check = AsyncMock(return_value=True)
    backend.write_anomalies = AsyncMock(return_value=5)
    backend.write_patterns = AsyncMock(return_value=10)
    return backend


class TestJobExecutor:
    """Tests for JobExecutor."""

    @pytest.mark.asyncio
    async def test_execute_metric_anomaly_empty_data(self, mock_backend):
        mock_backend.query_metrics = AsyncMock(return_value=QueryResult(
            data=pd.DataFrame(),
            total_rows=0,
            query_time_ms=5.0,
        ))

        executor = JobExecutor(backend=mock_backend)
        config = JobConfig(
            job_type=JobType.METRIC_ANOMALY_DETECTION,
            name="Test",
            metric_names=["cpu"],
        )
        result = await executor.execute(config)

        assert result.status == JobStatus.COMPLETED
        assert result.records_processed == 0
        assert result.anomalies_found == 0

    @pytest.mark.asyncio
    async def test_execute_metric_anomaly_with_data(self, mock_backend, sample_metric_data):
        mock_backend.query_metrics = AsyncMock(return_value=QueryResult(
            data=sample_metric_data,
            total_rows=len(sample_metric_data),
            query_time_ms=50.0,
        ))

        executor = JobExecutor(backend=mock_backend)
        config = JobConfig(
            job_type=JobType.METRIC_ANOMALY_DETECTION,
            name="Test Anomaly Detection",
            metric_names=["cpu_percent"],
            model_params={"contamination": 0.1},
            save_model=False,
            write_results=True,
        )
        result = await executor.execute(config)

        assert result.status == JobStatus.COMPLETED
        assert result.records_processed == len(sample_metric_data)
        assert result.anomalies_found > 0

    @pytest.mark.asyncio
    async def test_execute_log_pattern_empty_data(self, mock_backend):
        mock_backend.query_logs = AsyncMock(return_value=QueryResult(
            data=pd.DataFrame(),
            total_rows=0,
            query_time_ms=5.0,
        ))

        executor = JobExecutor(backend=mock_backend)
        config = JobConfig(
            job_type=JobType.LOG_PATTERN_ANALYSIS,
            name="Test",
        )
        result = await executor.execute(config)

        assert result.status == JobStatus.COMPLETED
        assert result.records_processed == 0

    @pytest.mark.asyncio
    async def test_execute_log_pattern_with_data(self, mock_backend, sample_log_data):
        mock_backend.query_logs = AsyncMock(return_value=QueryResult(
            data=sample_log_data,
            total_rows=len(sample_log_data),
            query_time_ms=30.0,
        ))

        executor = JobExecutor(backend=mock_backend)
        config = JobConfig(
            job_type=JobType.LOG_PATTERN_ANALYSIS,
            name="Test Pattern Analysis",
            model_params={"depth": 4, "sim_th": 0.4},
            save_model=False,
            write_results=True,
        )
        result = await executor.execute(config)

        assert result.status == JobStatus.COMPLETED
        assert result.records_processed == len(sample_log_data)
        assert result.patterns_found > 0

    @pytest.mark.asyncio
    async def test_execute_log_categorization_with_data(self, mock_backend, sample_log_data):
        mock_backend.query_logs = AsyncMock(return_value=QueryResult(
            data=sample_log_data,
            total_rows=len(sample_log_data),
            query_time_ms=30.0,
        ))

        executor = JobExecutor(backend=mock_backend)
        config = JobConfig(
            job_type=JobType.LOG_CATEGORIZATION,
            name="Test Categorization",
            model_params={"min_cluster_size": 5, "min_samples": 3},
            save_model=False,
            write_results=True,
        )
        result = await executor.execute(config)

        assert result.status == JobStatus.COMPLETED
        assert result.records_processed == len(sample_log_data)

    @pytest.mark.asyncio
    async def test_execute_trace_latency_empty_data(self, mock_backend):
        mock_backend.query_traces = AsyncMock(return_value=QueryResult(
            data=pd.DataFrame(),
            total_rows=0,
            query_time_ms=5.0,
        ))

        executor = JobExecutor(backend=mock_backend)
        config = JobConfig(
            job_type=JobType.TRACE_LATENCY_ANOMALY,
            name="Test",
            service_names=["payment-service"],
        )
        result = await executor.execute(config)

        assert result.status == JobStatus.COMPLETED
        assert result.records_processed == 0

    @pytest.mark.asyncio
    async def test_execute_trace_latency_with_data(self, mock_backend, sample_trace_data):
        mock_backend.query_traces = AsyncMock(return_value=QueryResult(
            data=sample_trace_data,
            total_rows=len(sample_trace_data),
            query_time_ms=40.0,
        ))

        executor = JobExecutor(backend=mock_backend)
        config = JobConfig(
            job_type=JobType.TRACE_LATENCY_ANOMALY,
            name="Test Trace Latency",
            service_names=["payment-service"],
            model_params={"contamination": 0.05},
            save_model=False,
            write_results=True,
        )
        result = await executor.execute(config)

        assert result.status == JobStatus.COMPLETED
        assert result.records_processed == len(sample_trace_data)
        assert result.anomalies_found > 0

    @pytest.mark.asyncio
    async def test_execute_unsupported_type(self, mock_backend):
        executor = JobExecutor(backend=mock_backend)
        config = JobConfig(
            job_type=JobType.MULTI_SIGNAL_CORRELATION,
            name="Unsupported",
        )
        result = await executor.execute(config)

        assert result.status == JobStatus.FAILED
        assert "Unsupported job type" in result.error_message

    @pytest.mark.asyncio
    async def test_execute_new_pattern_no_baseline(self, mock_backend, sample_log_data):
        mock_backend.query_logs = AsyncMock(return_value=QueryResult(
            data=sample_log_data,
            total_rows=len(sample_log_data),
            query_time_ms=10.0,
        ))

        executor = JobExecutor(backend=mock_backend)
        config = JobConfig(
            job_type=JobType.NEW_PATTERN_DETECTION,
            name="Test",
            model_params={},  # No baseline_model_path
        )
        result = await executor.execute(config)

        assert result.status == JobStatus.FAILED
        assert "baseline_model_path" in result.error_message

    @pytest.mark.asyncio
    async def test_execute_metric_baseline(self, mock_backend, sample_metric_data, tmp_path):
        mock_backend.query_metrics = AsyncMock(return_value=QueryResult(
            data=sample_metric_data,
            total_rows=len(sample_metric_data),
            query_time_ms=30.0,
        ))

        executor = JobExecutor(backend=mock_backend)
        executor._model_cache_dir = str(tmp_path)
        config = JobConfig(
            job_type=JobType.METRIC_BASELINE,
            name="Baseline Training",
            metric_names=["cpu_percent"],
            model_params={"contamination": 0.01},
            save_model=True,
        )
        result = await executor.execute(config)

        assert result.status == JobStatus.COMPLETED
        assert result.records_processed == len(sample_metric_data)
        assert result.model_path is not None

    @pytest.mark.asyncio
    async def test_time_range_from_config(self, mock_backend):
        executor = JobExecutor(backend=mock_backend)
        config = JobConfig(
            job_type=JobType.METRIC_ANOMALY_DETECTION,
            name="Test",
            lookback_hours=12,
        )
        time_range = executor._get_time_range(config)

        assert time_range.start < time_range.end
        delta = time_range.end - time_range.start
        assert abs(delta.total_seconds() - 12 * 3600) < 5  # within 5s tolerance

    @pytest.mark.asyncio
    async def test_time_range_explicit(self, mock_backend):
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end = datetime(2024, 1, 2, tzinfo=timezone.utc)

        executor = JobExecutor(backend=mock_backend)
        config = JobConfig(
            job_type=JobType.METRIC_ANOMALY_DETECTION,
            name="Test",
            time_range_start=start,
            time_range_end=end,
        )
        time_range = executor._get_time_range(config)

        assert time_range.start == start
        assert time_range.end == end
