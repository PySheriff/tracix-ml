"""ClickHouse backend adapter."""

import time
from typing import Any

import clickhouse_connect
import pandas as pd
import structlog

from tracix_ml.backends.base import DataBackend, QueryResult, TimeRange
from tracix_ml.config import settings

logger = structlog.get_logger()


class ClickHouseBackend(DataBackend):
    """ClickHouse data backend implementation."""

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        database: str | None = None,
        user: str | None = None,
        password: str | None = None,
        secure: bool | None = None,
        tenant_id: str | None = None,
    ):
        self.host = host or settings.clickhouse_host
        self.port = port or settings.clickhouse_port
        self.database = database or settings.clickhouse_database
        self.user = user or settings.clickhouse_user
        self.password = password or settings.clickhouse_password
        self.secure = secure if secure is not None else settings.clickhouse_secure
        self.tenant_id = tenant_id or settings.tenant_id
        self._client: clickhouse_connect.driver.Client | None = None

    async def connect(self) -> None:
        """Establish connection to ClickHouse."""
        self._client = clickhouse_connect.get_client(
            host=self.host,
            port=self.port,
            database=self.database,
            username=self.user,
            password=self.password,
            secure=self.secure,
        )
        logger.info("Connected to ClickHouse", host=self.host, database=self.database)

    async def disconnect(self) -> None:
        """Close connection to ClickHouse."""
        if self._client:
            self._client.close()
            self._client = None
            logger.info("Disconnected from ClickHouse")

    async def health_check(self) -> bool:
        """Check if ClickHouse is healthy."""
        if not self._client:
            return False
        try:
            result = self._client.query("SELECT 1")
            return result.result_rows[0][0] == 1
        except Exception as e:
            logger.error("ClickHouse health check failed", error=str(e))
            return False

    def _add_tenant_filter(self, where_clause: str) -> str:
        """Add tenant isolation filter if tenant_id is set."""
        if self.tenant_id:
            tenant_filter = f"tenant_id = '{self.tenant_id}'"
            if where_clause:
                return f"{tenant_filter} AND ({where_clause})"
            return tenant_filter
        return where_clause

    async def query_metrics(
        self,
        metric_names: list[str],
        time_range: TimeRange,
        filters: dict[str, Any] | None = None,
        group_by: list[str] | None = None,
        limit: int = 10000,
    ) -> QueryResult:
        """Query metric data from ClickHouse."""
        if not self._client:
            raise RuntimeError("Not connected to ClickHouse")

        metrics_list = ", ".join(f"'{m}'" for m in metric_names)
        where_parts = [
            time_range.to_clickhouse_expr(),
            f"metric_name IN ({metrics_list})",
        ]

        if filters:
            for key, value in filters.items():
                if isinstance(value, list):
                    values = ", ".join(f"'{v}'" for v in value)
                    where_parts.append(f"{key} IN ({values})")
                else:
                    where_parts.append(f"{key} = '{value}'")

        where_clause = self._add_tenant_filter(" AND ".join(where_parts))

        group_clause = ""
        select_fields = "timestamp, metric_name, value, labels"
        if group_by:
            group_clause = f"GROUP BY {', '.join(group_by)}"
            select_fields = f"{', '.join(group_by)}, avg(value) as value"

        query = f"""
            SELECT {select_fields}
            FROM metrics
            WHERE {where_clause}
            {group_clause}
            ORDER BY timestamp
            LIMIT {limit}
        """

        start_time = time.perf_counter()
        result = self._client.query(query)
        query_time = (time.perf_counter() - start_time) * 1000

        df = pd.DataFrame(result.result_rows, columns=result.column_names)

        return QueryResult(
            data=df,
            total_rows=len(df),
            query_time_ms=query_time,
        )

    async def query_logs(
        self,
        time_range: TimeRange,
        filters: dict[str, Any] | None = None,
        fields: list[str] | None = None,
        limit: int = 10000,
    ) -> QueryResult:
        """Query log data from ClickHouse."""
        if not self._client:
            raise RuntimeError("Not connected to ClickHouse")

        select_fields = ", ".join(fields) if fields else "*"
        where_parts = [time_range.to_clickhouse_expr()]

        if filters:
            for key, value in filters.items():
                if isinstance(value, list):
                    values = ", ".join(f"'{v}'" for v in value)
                    where_parts.append(f"{key} IN ({values})")
                elif isinstance(value, str) and "*" in value:
                    # Wildcard search
                    pattern = value.replace("*", "%")
                    where_parts.append(f"{key} LIKE '{pattern}'")
                else:
                    where_parts.append(f"{key} = '{value}'")

        where_clause = self._add_tenant_filter(" AND ".join(where_parts))

        query = f"""
            SELECT {select_fields}
            FROM logs
            WHERE {where_clause}
            ORDER BY timestamp DESC
            LIMIT {limit}
        """

        start_time = time.perf_counter()
        result = self._client.query(query)
        query_time = (time.perf_counter() - start_time) * 1000

        df = pd.DataFrame(result.result_rows, columns=result.column_names)

        return QueryResult(
            data=df,
            total_rows=len(df),
            query_time_ms=query_time,
        )

    async def query_traces(
        self,
        time_range: TimeRange,
        service_names: list[str] | None = None,
        filters: dict[str, Any] | None = None,
        limit: int = 10000,
    ) -> QueryResult:
        """Query trace data from ClickHouse."""
        if not self._client:
            raise RuntimeError("Not connected to ClickHouse")

        where_parts = [time_range.to_clickhouse_expr()]

        if service_names:
            services = ", ".join(f"'{s}'" for s in service_names)
            where_parts.append(f"service_name IN ({services})")

        if filters:
            for key, value in filters.items():
                if isinstance(value, list):
                    values = ", ".join(f"'{v}'" for v in value)
                    where_parts.append(f"{key} IN ({values})")
                else:
                    where_parts.append(f"{key} = '{value}'")

        where_clause = self._add_tenant_filter(" AND ".join(where_parts))

        query = f"""
            SELECT
                trace_id,
                span_id,
                parent_span_id,
                service_name,
                operation_name,
                timestamp,
                duration_ns,
                status_code,
                attributes
            FROM traces
            WHERE {where_clause}
            ORDER BY timestamp DESC
            LIMIT {limit}
        """

        start_time = time.perf_counter()
        result = self._client.query(query)
        query_time = (time.perf_counter() - start_time) * 1000

        df = pd.DataFrame(result.result_rows, columns=result.column_names)

        return QueryResult(
            data=df,
            total_rows=len(df),
            query_time_ms=query_time,
        )

    async def query_custom(
        self,
        query: str,
        params: dict[str, Any] | None = None,
    ) -> QueryResult:
        """Execute a custom query."""
        if not self._client:
            raise RuntimeError("Not connected to ClickHouse")

        start_time = time.perf_counter()
        result = self._client.query(query, parameters=params)
        query_time = (time.perf_counter() - start_time) * 1000

        df = pd.DataFrame(result.result_rows, columns=result.column_names)

        return QueryResult(
            data=df,
            total_rows=len(df),
            query_time_ms=query_time,
        )

    async def write_anomalies(
        self,
        anomalies: pd.DataFrame,
        job_id: str,
    ) -> int:
        """Write detected anomalies to ClickHouse."""
        if not self._client:
            raise RuntimeError("Not connected to ClickHouse")

        if anomalies.empty:
            return 0

        # Add job metadata
        anomalies = anomalies.copy()
        anomalies["job_id"] = job_id
        if self.tenant_id:
            anomalies["tenant_id"] = self.tenant_id

        self._client.insert_df("ml_anomalies", anomalies)

        logger.info(
            "Wrote anomalies to ClickHouse",
            job_id=job_id,
            count=len(anomalies),
        )

        return len(anomalies)

    async def write_patterns(
        self,
        patterns: pd.DataFrame,
        job_id: str,
    ) -> int:
        """Write discovered log patterns to ClickHouse."""
        if not self._client:
            raise RuntimeError("Not connected to ClickHouse")

        if patterns.empty:
            return 0

        patterns = patterns.copy()
        patterns["job_id"] = job_id
        if self.tenant_id:
            patterns["tenant_id"] = self.tenant_id

        self._client.insert_df("ml_log_patterns", patterns)

        logger.info(
            "Wrote log patterns to ClickHouse",
            job_id=job_id,
            count=len(patterns),
        )

        return len(patterns)
