"""Base classes for ML models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

import pandas as pd


class ModelType(str, Enum):
    """Types of ML models."""
    ISOLATION_FOREST = "isolation_forest"
    DRAIN_PARSER = "drain_parser"
    HDBSCAN = "hdbscan"
    PROPHET = "prophet"
    LOCAL_OUTLIER_FACTOR = "lof"
    ONE_CLASS_SVM = "ocsvm"


@dataclass
class AnomalyResult:
    """Result of anomaly detection."""

    timestamp: datetime
    entity_id: str
    entity_type: str
    metric_name: str | None
    value: float
    anomaly_score: float
    is_anomaly: bool
    severity: str  # low, medium, high, critical
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class PatternResult:
    """Result of log pattern analysis."""

    pattern_id: str
    pattern_template: str
    sample_logs: list[str]
    count: int
    first_seen: datetime
    last_seen: datetime
    parameters: list[str]
    cluster_id: int | None = None


class MLModel(ABC):
    """Abstract base class for ML models."""

    model_type: ModelType
    name: str
    version: str = "1.0.0"

    @abstractmethod
    def fit(self, data: pd.DataFrame) -> None:
        """Train the model on data."""
        pass

    @abstractmethod
    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """Make predictions on new data."""
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """Save model to disk."""
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """Load model from disk."""
        pass

    @abstractmethod
    def get_params(self) -> dict[str, Any]:
        """Get model parameters."""
        pass

    @abstractmethod
    def set_params(self, **params: Any) -> None:
        """Set model parameters."""
        pass


class AnomalyDetector(MLModel):
    """Base class for anomaly detection models."""

    @abstractmethod
    def detect_anomalies(
        self,
        data: pd.DataFrame,
        threshold: float | None = None,
    ) -> list[AnomalyResult]:
        """Detect anomalies in the data."""
        pass

    @abstractmethod
    def get_anomaly_scores(self, data: pd.DataFrame) -> pd.Series:
        """Get anomaly scores for each data point."""
        pass


class LogAnalyzer(MLModel):
    """Base class for log analysis models."""

    @abstractmethod
    def analyze_logs(
        self,
        logs: pd.DataFrame,
        message_column: str = "message",
    ) -> list[PatternResult]:
        """Analyze logs and extract patterns."""
        pass
