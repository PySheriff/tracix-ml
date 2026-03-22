"""Abstract base class for data backends."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd


@dataclass
class QueryResult:
    """Result of a backend query."""

    data: pd.DataFrame
    total_rows: int
    query_time_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TimeRange:
    """Time range for queries."""

    start: datetime
    end: datetime

    def to_clickhouse_expr(self) -> str:
        """Convert to ClickHouse timestamp expression."""
        return (
            f"timestamp >= toDateTime64('{self.start.isoformat()}', 3) "
            f"AND timestamp < toDateTime64('{self.end.isoformat()}', 3)"
        )

    def to_elasticsearch_range(self) -> dict[str, Any]:
        """Convert to Elasticsearch range query."""
        return {
            "range": {
                "@timestamp": {
                    "gte": self.start.isoformat(),
                    "lt": self.end.isoformat()
                }
            }
        }


class DataBackend(ABC):
    """Abstract base class for data backends."""

    @abstractmethod
    async def connect(self) -> None:
        """Establish connection to the backend."""
        pass

    @abstractmethod
    async def disconnect(self) -> None:
        """Close connection to the backend."""
        pass

    @abstractmethod
    async def health_check(self) -> bool:
        """Check if the backend is healthy."""
        pass

    @abstractmethod
    async def query_metrics(
        self,
        metric_names: list[str],
        time_range: TimeRange,
        filters: dict[str, Any] | None = None,
        group_by: list[str] | None = None,
        limit: int = 10000,
    ) -> QueryResult:
        """Query metric data from the backend."""
        pass

    @abstractmethod
    async def query_logs(
        self,
        time_range: TimeRange,
        filters: dict[str, Any] | None = None,
        fields: list[str] | None = None,
        limit: int = 10000,
    ) -> QueryResult:
        """Query log data from the backend."""
        pass

    @abstractmethod
    async def query_traces(
        self,
        time_range: TimeRange,
        service_names: list[str] | None = None,
        filters: dict[str, Any] | None = None,
        limit: int = 10000,
    ) -> QueryResult:
        """Query trace data from the backend."""
        pass

    @abstractmethod
    async def query_custom(
        self,
        query: str,
        params: dict[str, Any] | None = None,
    ) -> QueryResult:
        """Execute a custom query."""
        pass

    @abstractmethod
    async def write_anomalies(
        self,
        anomalies: pd.DataFrame,
        job_id: str,
    ) -> int:
        """Write detected anomalies back to the backend."""
        pass

    @abstractmethod
    async def write_patterns(
        self,
        patterns: pd.DataFrame,
        job_id: str,
    ) -> int:
        """Write discovered log patterns back to the backend."""
        pass
