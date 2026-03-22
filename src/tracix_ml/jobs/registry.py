"""Registry of prebuilt ML jobs."""

from tracix_ml.jobs.types import JobConfig, JobDefinition, JobType

# Singleton registry
_registry: "JobRegistry | None" = None


class JobRegistry:
    """Registry of prebuilt and custom ML jobs."""

    def __init__(self):
        self._jobs: dict[str, JobDefinition] = {}
        self._register_prebuilt_jobs()

    def _register_prebuilt_jobs(self):
        """Register all prebuilt OOTB jobs."""

        # Log Pattern Analysis
        self.register(JobDefinition(
            job_type=JobType.LOG_PATTERN_ANALYSIS,
            name="Log Pattern Analysis",
            description="Analyze logs to extract recurring patterns using Drain algorithm. "
                       "Identifies log templates and variable parameters.",
            default_config=JobConfig(
                job_type=JobType.LOG_PATTERN_ANALYSIS,
                name="Log Pattern Analysis",
                lookback_hours=24,
                batch_size=50000,
                model_params={
                    "depth": 4,
                    "sim_th": 0.4,
                    "max_children": 100,
                },
            ),
            executor=lambda config, data: None,  # Handled by JobExecutor
            category="logs",
            tags=["logs", "patterns", "parsing"],
        ))

        # Log Categorization
        self.register(JobDefinition(
            job_type=JobType.LOG_CATEGORIZATION,
            name="Log Categorization",
            description="Cluster logs into semantic categories using HDBSCAN. "
                       "Groups similar logs without predefined categories.",
            default_config=JobConfig(
                job_type=JobType.LOG_CATEGORIZATION,
                name="Log Categorization",
                lookback_hours=24,
                batch_size=50000,
                model_params={
                    "min_cluster_size": 10,
                    "min_samples": 5,
                    "max_features": 5000,
                },
            ),
            executor=lambda config, data: None,
            category="logs",
            tags=["logs", "clustering", "categorization"],
        ))

        # Log Anomaly Detection
        self.register(JobDefinition(
            job_type=JobType.LOG_ANOMALY_DETECTION,
            name="Log Anomaly Detection",
            description="Detect anomalous log entries that don't fit normal patterns. "
                       "Uses HDBSCAN noise detection to identify outliers.",
            default_config=JobConfig(
                job_type=JobType.LOG_ANOMALY_DETECTION,
                name="Log Anomaly Detection",
                lookback_hours=1,
                batch_size=10000,
                model_params={
                    "min_cluster_size": 5,
                    "min_samples": 3,
                },
            ),
            executor=lambda config, data: None,
            category="logs",
            tags=["logs", "anomaly", "detection"],
        ))

        # New Pattern Detection
        self.register(JobDefinition(
            job_type=JobType.NEW_PATTERN_DETECTION,
            name="New Log Pattern Detection",
            description="Detect log patterns not seen in baseline training data. "
                       "Useful for identifying new error types or application changes.",
            default_config=JobConfig(
                job_type=JobType.NEW_PATTERN_DETECTION,
                name="New Pattern Detection",
                lookback_hours=1,
                batch_size=10000,
                model_params={},
            ),
            executor=lambda config, data: None,
            category="logs",
            tags=["logs", "patterns", "change-detection"],
        ))

        # Metric Anomaly Detection
        self.register(JobDefinition(
            job_type=JobType.METRIC_ANOMALY_DETECTION,
            name="Metric Anomaly Detection",
            description="Detect anomalies in metric time series using Isolation Forest. "
                       "Identifies unusual metric values based on learned patterns.",
            default_config=JobConfig(
                job_type=JobType.METRIC_ANOMALY_DETECTION,
                name="Metric Anomaly Detection",
                lookback_hours=24,
                batch_size=100000,
                model_params={
                    "n_estimators": 100,
                    "contamination": 0.1,
                },
            ),
            executor=lambda config, data: None,
            category="metrics",
            tags=["metrics", "anomaly", "isolation-forest"],
        ))

        # Metric Forecasting
        self.register(JobDefinition(
            job_type=JobType.METRIC_FORECASTING,
            name="Metric Forecasting",
            description="Forecast metric values and detect deviations using Prophet. "
                       "Accounts for seasonality and trends.",
            default_config=JobConfig(
                job_type=JobType.METRIC_FORECASTING,
                name="Metric Forecasting",
                lookback_hours=168,  # 1 week
                batch_size=50000,
                model_params={
                    "interval_width": 0.95,
                    "changepoint_prior_scale": 0.05,
                    "yearly_seasonality": False,
                    "weekly_seasonality": True,
                    "daily_seasonality": True,
                },
            ),
            executor=lambda config, data: None,
            category="metrics",
            tags=["metrics", "forecasting", "prophet", "seasonality"],
        ))

        # Metric Baseline
        self.register(JobDefinition(
            job_type=JobType.METRIC_BASELINE,
            name="Metric Baseline Training",
            description="Train baseline models on metric data for future anomaly detection. "
                       "Run on known-good data to establish normal behavior.",
            default_config=JobConfig(
                job_type=JobType.METRIC_BASELINE,
                name="Metric Baseline",
                lookback_hours=168,  # 1 week
                batch_size=100000,
                model_params={
                    "n_estimators": 200,
                    "contamination": 0.01,  # Low contamination for baseline
                },
            ),
            executor=lambda config, data: None,
            category="metrics",
            tags=["metrics", "baseline", "training"],
        ))

        # Trace Latency Anomaly
        self.register(JobDefinition(
            job_type=JobType.TRACE_LATENCY_ANOMALY,
            name="Trace Latency Anomaly Detection",
            description="Detect unusually slow traces and spans. "
                       "Identifies latency outliers per service and operation.",
            default_config=JobConfig(
                job_type=JobType.TRACE_LATENCY_ANOMALY,
                name="Trace Latency Anomaly",
                lookback_hours=24,
                batch_size=50000,
                model_params={
                    "n_estimators": 100,
                    "contamination": 0.05,
                },
            ),
            executor=lambda config, data: None,
            category="traces",
            tags=["traces", "latency", "anomaly", "apm"],
        ))

    def register(self, definition: JobDefinition) -> None:
        """Register a job definition."""
        key = f"{definition.job_type.value}:{definition.name}"
        self._jobs[key] = definition

    def get(self, job_type: JobType | str, name: str | None = None) -> JobDefinition | None:
        """Get a job definition by type and optionally name."""
        if isinstance(job_type, str):
            job_type = JobType(job_type)

        if name:
            key = f"{job_type.value}:{name}"
            return self._jobs.get(key)

        # Return first matching job type
        for key, definition in self._jobs.items():
            if definition.job_type == job_type:
                return definition
        return None

    def list_jobs(
        self,
        category: str | None = None,
        tags: list[str] | None = None,
    ) -> list[JobDefinition]:
        """List all registered jobs, optionally filtered."""
        jobs = list(self._jobs.values())

        if category:
            jobs = [j for j in jobs if j.category == category]

        if tags:
            jobs = [j for j in jobs if any(t in j.tags for t in tags)]

        return jobs

    def list_categories(self) -> list[str]:
        """List all job categories."""
        return list(set(j.category for j in self._jobs.values()))


def get_registry() -> JobRegistry:
    """Get the singleton job registry."""
    global _registry
    if _registry is None:
        _registry = JobRegistry()
    return _registry
