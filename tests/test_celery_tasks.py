"""Tests for Celery task execution."""

from unittest.mock import patch, AsyncMock, MagicMock
from datetime import datetime, timezone

import pytest

from tracix_ml.jobs.types import JobType, JobStatus, JobConfig, JobResult


class TestExecuteJobTask:
    """Tests for the execute_job_task Celery task."""

    @patch("tracix_ml.tasks.job_tasks.asyncio")
    @patch("tracix_ml.tasks.job_tasks.JobExecutor")
    def test_execute_job_task_metric_anomaly(self, MockExecutor, mock_asyncio):
        from tracix_ml.tasks.job_tasks import execute_job_task

        mock_result = JobResult(
            job_id="test-123",
            job_type=JobType.METRIC_ANOMALY_DETECTION,
            status=JobStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
            anomalies_found=3,
            records_processed=500,
        )

        mock_executor = MagicMock()
        MockExecutor.return_value = mock_executor
        mock_asyncio.run.return_value = mock_result

        config_dict = {
            "job_type": "metric_anomaly_detection",
            "name": "Test Job",
            "lookback_hours": 24,
            "batch_size": 10000,
            "filters": {},
            "metric_names": ["cpu"],
            "service_names": [],
            "log_levels": [],
            "model_params": {"n_estimators": 100},
            "timeout_seconds": 3600,
            "save_model": True,
            "write_results": True,
            "schedule_cron": None,
            "enabled": True,
            "time_range_start": None,
            "time_range_end": None,
            "description": "",
        }

        # Push a fake request context so self.request.id works
        execute_job_task.push_request(id="celery-task-id")
        try:
            result = execute_job_task.run(config_dict)
        finally:
            execute_job_task.pop_request()

        assert result["job_id"] == "test-123"
        assert result["job_type"] == "metric_anomaly_detection"
        assert result["status"] == "completed"
        assert result["anomalies_found"] == 3
        assert result["records_processed"] == 500

    @patch("tracix_ml.tasks.job_tasks.asyncio")
    @patch("tracix_ml.tasks.job_tasks.JobExecutor")
    def test_execute_job_task_failed(self, MockExecutor, mock_asyncio):
        from tracix_ml.tasks.job_tasks import execute_job_task

        mock_result = JobResult(
            job_id="test-456",
            job_type=JobType.LOG_PATTERN_ANALYSIS,
            status=JobStatus.FAILED,
            started_at=datetime.now(timezone.utc),
            error_message="Backend unavailable",
        )

        mock_executor = MagicMock()
        MockExecutor.return_value = mock_executor
        mock_asyncio.run.return_value = mock_result

        config_dict = {
            "job_type": "log_pattern_analysis",
            "name": "Failing Job",
            "lookback_hours": 1,
            "batch_size": 5000,
            "filters": {},
            "metric_names": [],
            "service_names": [],
            "log_levels": [],
            "model_params": {},
            "timeout_seconds": 3600,
            "save_model": False,
            "write_results": False,
            "schedule_cron": None,
            "enabled": True,
            "time_range_start": None,
            "time_range_end": None,
            "description": "",
        }

        execute_job_task.push_request(id="celery-task-id")
        try:
            result = execute_job_task.run(config_dict)
        finally:
            execute_job_task.pop_request()

        assert result["status"] == "failed"
        assert result["error_message"] == "Backend unavailable"


class TestScheduledJobTask:
    """Tests for the scheduled_job_task Celery task."""

    @patch("tracix_ml.tasks.job_tasks.asyncio")
    @patch("tracix_ml.tasks.job_tasks.JobExecutor")
    def test_scheduled_job_runs_prebuilt(self, MockExecutor, mock_asyncio):
        from tracix_ml.tasks.job_tasks import scheduled_job_task

        mock_result = JobResult(
            job_id="sched-123",
            job_type=JobType.METRIC_ANOMALY_DETECTION,
            status=JobStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
            anomalies_found=2,
            records_processed=1000,
        )

        mock_executor = MagicMock()
        MockExecutor.return_value = mock_executor
        mock_asyncio.run.return_value = mock_result

        result = scheduled_job_task("metric_anomaly_detection")

        assert result["job_type"] == "metric_anomaly_detection"
        assert result["status"] == "completed"
        assert result["anomalies_found"] == 2

    def test_scheduled_job_unknown_type_raises(self):
        from tracix_ml.tasks.job_tasks import scheduled_job_task

        with pytest.raises(ValueError, match="not a valid"):
            scheduled_job_task("nonexistent_job_type")

    @patch("tracix_ml.tasks.job_tasks.asyncio")
    @patch("tracix_ml.tasks.job_tasks.JobExecutor")
    def test_scheduled_job_with_overrides(self, MockExecutor, mock_asyncio):
        from tracix_ml.tasks.job_tasks import scheduled_job_task

        mock_result = JobResult(
            job_id="sched-456",
            job_type=JobType.LOG_PATTERN_ANALYSIS,
            status=JobStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
            patterns_found=10,
            records_processed=5000,
        )

        mock_executor = MagicMock()
        MockExecutor.return_value = mock_executor
        mock_asyncio.run.return_value = mock_result

        result = scheduled_job_task(
            "log_pattern_analysis",
            config_overrides={"lookback_hours": 48},
        )

        assert result["status"] == "completed"
        assert result["patterns_found"] == 10
