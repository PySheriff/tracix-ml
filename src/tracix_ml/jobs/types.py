"""Job type definitions and schemas."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable

import pandas as pd


class JobType(str, Enum):
    """Types of ML jobs."""
    # Log Analysis
    LOG_PATTERN_ANALYSIS = "log_pattern_analysis"
    LOG_CATEGORIZATION = "log_categorization"
    LOG_ANOMALY_DETECTION = "log_anomaly_detection"
    NEW_PATTERN_DETECTION = "new_pattern_detection"

    # Metric Analysis
    METRIC_ANOMALY_DETECTION = "metric_anomaly_detection"
    METRIC_FORECASTING = "metric_forecasting"
    METRIC_BASELINE = "metric_baseline"

    # Trace Analysis
    TRACE_LATENCY_ANOMALY = "trace_latency_anomaly"
    TRACE_ERROR_PATTERN = "trace_error_pattern"

    # Multi-signal
    MULTI_SIGNAL_CORRELATION = "multi_signal_correlation"

    # Custom
    CUSTOM = "custom"


class JobStatus(str, Enum):
    """Job execution status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class JobConfig:
    """Configuration for an ML job."""

    job_type: JobType
    name: str
    description: str = ""

    # Time range
    lookback_hours: int = 24
    time_range_start: datetime | None = None
    time_range_end: datetime | None = None

    # Data selection
    filters: dict[str, Any] = field(default_factory=dict)
    metric_names: list[str] = field(default_factory=list)
    service_names: list[str] = field(default_factory=list)
    log_levels: list[str] = field(default_factory=list)

    # Model parameters
    model_params: dict[str, Any] = field(default_factory=dict)

    # Execution
    batch_size: int = 10000
    timeout_seconds: int = 3600
    save_model: bool = True
    write_results: bool = True

    # Schedule (for recurring jobs)
    schedule_cron: str | None = None
    enabled: bool = True


@dataclass
class JobResult:
    """Result of a completed ML job."""

    job_id: str
    job_type: JobType
    status: JobStatus
    started_at: datetime
    completed_at: datetime | None = None

    # Results
    anomalies_found: int = 0
    patterns_found: int = 0
    records_processed: int = 0

    # Artifacts
    model_path: str | None = None
    results_written: int = 0

    # Errors
    error_message: str | None = None
    error_traceback: str | None = None

    # Metadata
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class JobDefinition:
    """Definition of a prebuilt or custom job."""

    job_type: JobType
    name: str
    description: str
    default_config: JobConfig
    executor: Callable[[JobConfig, pd.DataFrame], JobResult]
    category: str = "general"
    tags: list[str] = field(default_factory=list)
