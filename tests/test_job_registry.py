"""Tests for the job registry and job types."""

import pytest

from tracix_ml.jobs.types import JobType, JobStatus, JobConfig, JobResult, JobDefinition
from tracix_ml.jobs.registry import JobRegistry, get_registry


class TestJobTypes:
    """Tests for job type enums and dataclasses."""

    def test_job_type_values(self):
        assert JobType.LOG_PATTERN_ANALYSIS == "log_pattern_analysis"
        assert JobType.METRIC_ANOMALY_DETECTION == "metric_anomaly_detection"
        assert JobType.METRIC_FORECASTING == "metric_forecasting"
        assert JobType.TRACE_LATENCY_ANOMALY == "trace_latency_anomaly"

    def test_job_status_values(self):
        assert JobStatus.PENDING == "pending"
        assert JobStatus.RUNNING == "running"
        assert JobStatus.COMPLETED == "completed"
        assert JobStatus.FAILED == "failed"
        assert JobStatus.CANCELLED == "cancelled"

    def test_job_config_defaults(self):
        config = JobConfig(
            job_type=JobType.METRIC_ANOMALY_DETECTION,
            name="Test Job",
        )
        assert config.lookback_hours == 24
        assert config.batch_size == 10000
        assert config.timeout_seconds == 3600
        assert config.save_model is True
        assert config.write_results is True
        assert config.enabled is True
        assert config.filters == {}
        assert config.metric_names == []

    def test_job_config_custom(self):
        config = JobConfig(
            job_type=JobType.LOG_PATTERN_ANALYSIS,
            name="Custom Job",
            lookback_hours=48,
            batch_size=50000,
            model_params={"depth": 6},
            metric_names=["cpu", "memory"],
        )
        assert config.lookback_hours == 48
        assert config.batch_size == 50000
        assert config.model_params == {"depth": 6}
        assert config.metric_names == ["cpu", "memory"]

    def test_job_result_defaults(self):
        from datetime import datetime, timezone
        result = JobResult(
            job_id="test-123",
            job_type=JobType.METRIC_ANOMALY_DETECTION,
            status=JobStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
        )
        assert result.anomalies_found == 0
        assert result.patterns_found == 0
        assert result.records_processed == 0
        assert result.error_message is None


class TestJobRegistry:
    """Tests for the job registry."""

    def test_registry_init_has_prebuilt_jobs(self):
        registry = JobRegistry()
        jobs = registry.list_jobs()
        assert len(jobs) >= 8  # 8 prebuilt jobs

    def test_registry_get_by_type(self):
        registry = JobRegistry()

        job = registry.get(JobType.LOG_PATTERN_ANALYSIS)
        assert job is not None
        assert job.job_type == JobType.LOG_PATTERN_ANALYSIS
        assert job.name == "Log Pattern Analysis"

    def test_registry_get_by_string(self):
        registry = JobRegistry()
        job = registry.get("metric_anomaly_detection")
        assert job is not None
        assert job.job_type == JobType.METRIC_ANOMALY_DETECTION

    def test_registry_get_by_type_and_name(self):
        registry = JobRegistry()
        job = registry.get(JobType.METRIC_FORECASTING, "Metric Forecasting")
        assert job is not None
        assert job.job_type == JobType.METRIC_FORECASTING

    def test_registry_get_nonexistent(self):
        registry = JobRegistry()
        job = registry.get(JobType.CUSTOM)
        assert job is None

    def test_registry_list_by_category(self):
        registry = JobRegistry()

        log_jobs = registry.list_jobs(category="logs")
        assert len(log_jobs) >= 3  # pattern, categorization, anomaly, new pattern

        metric_jobs = registry.list_jobs(category="metrics")
        assert len(metric_jobs) >= 2  # anomaly, forecasting, baseline

        trace_jobs = registry.list_jobs(category="traces")
        assert len(trace_jobs) >= 1  # latency anomaly

    def test_registry_list_by_tags(self):
        registry = JobRegistry()

        anomaly_jobs = registry.list_jobs(tags=["anomaly"])
        assert len(anomaly_jobs) >= 2

        pattern_jobs = registry.list_jobs(tags=["patterns"])
        assert len(pattern_jobs) >= 1

    def test_registry_list_categories(self):
        registry = JobRegistry()
        categories = registry.list_categories()
        assert "logs" in categories
        assert "metrics" in categories
        assert "traces" in categories

    def test_registry_register_custom(self):
        registry = JobRegistry()
        initial_count = len(registry.list_jobs())

        custom_def = JobDefinition(
            job_type=JobType.CUSTOM,
            name="My Custom Job",
            description="A custom job",
            default_config=JobConfig(
                job_type=JobType.CUSTOM,
                name="My Custom Job",
            ),
            executor=lambda config, data: None,
            category="custom",
            tags=["custom"],
        )
        registry.register(custom_def)

        assert len(registry.list_jobs()) == initial_count + 1
        assert registry.get(JobType.CUSTOM, "My Custom Job") is not None

    def test_singleton_registry(self):
        # Reset singleton
        import tracix_ml.jobs.registry as reg
        reg._registry = None

        r1 = get_registry()
        r2 = get_registry()
        assert r1 is r2

    def test_prebuilt_job_configs_have_model_params(self):
        registry = JobRegistry()
        jobs = registry.list_jobs()

        for job in jobs:
            assert job.default_config is not None
            assert job.default_config.job_type == job.job_type
            # All prebuilt jobs should have a name
            assert job.name is not None
            assert len(job.name) > 0

    def test_prebuilt_log_pattern_analysis_config(self):
        registry = JobRegistry()
        job = registry.get(JobType.LOG_PATTERN_ANALYSIS)
        assert job is not None
        assert job.default_config.model_params.get("depth") == 4
        assert job.default_config.model_params.get("sim_th") == 0.4
        assert job.default_config.batch_size == 50000

    def test_prebuilt_metric_forecasting_config(self):
        registry = JobRegistry()
        job = registry.get(JobType.METRIC_FORECASTING)
        assert job is not None
        assert job.default_config.lookback_hours == 168  # 1 week
        assert job.default_config.model_params.get("weekly_seasonality") is True
        assert job.default_config.model_params.get("daily_seasonality") is True
