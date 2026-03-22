"""Elasticsearch backend adapter."""

import time
from typing import Any

import pandas as pd
import structlog
from elasticsearch import AsyncElasticsearch

from tracix_ml.backends.base import DataBackend, QueryResult, TimeRange
from tracix_ml.config import settings

logger = structlog.get_logger()


class ElasticsearchBackend(DataBackend):
    """Elasticsearch data backend implementation."""

    def __init__(
        self,
        hosts: list[str] | None = None,
        user: str | None = None,
        password: str | None = None,
        api_key: str | None = None,
        verify_certs: bool | None = None,
        index_prefix: str | None = None,
        tenant_id: str | None = None,
    ):
        self.hosts = hosts or settings.elasticsearch_hosts
        self.user = user or settings.elasticsearch_user
        self.password = password or settings.elasticsearch_password
        self.api_key = api_key or settings.elasticsearch_api_key
        self.verify_certs = verify_certs if verify_certs is not None else settings.elasticsearch_verify_certs
        self.index_prefix = index_prefix or settings.elasticsearch_index_prefix
        self.tenant_id = tenant_id or settings.tenant_id
        self._client: AsyncElasticsearch | None = None

    async def connect(self) -> None:
        """Establish connection to Elasticsearch."""
        auth_kwargs: dict[str, Any] = {}

        if self.api_key:
            auth_kwargs["api_key"] = self.api_key
        elif self.user and self.password:
            auth_kwargs["basic_auth"] = (self.user, self.password)

        self._client = AsyncElasticsearch(
            hosts=self.hosts,
            verify_certs=self.verify_certs,
            **auth_kwargs,
        )

        logger.info("Connected to Elasticsearch", hosts=self.hosts)

    async def disconnect(self) -> None:
        """Close connection to Elasticsearch."""
        if self._client:
            await self._client.close()
            self._client = None
            logger.info("Disconnected from Elasticsearch")

    async def health_check(self) -> bool:
        """Check if Elasticsearch is healthy."""
        if not self._client:
            return False
        try:
            health = await self._client.cluster.health()
            return health["status"] in ("green", "yellow")
        except Exception as e:
            logger.error("Elasticsearch health check failed", error=str(e))
            return False

    def _build_query(
        self,
        time_range: TimeRange,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build Elasticsearch query with tenant isolation."""
        must_clauses = [time_range.to_elasticsearch_range()]

        # Add tenant filter
        if self.tenant_id:
            must_clauses.append({"term": {"tenant_id": self.tenant_id}})

        # Add additional filters
        if filters:
            for key, value in filters.items():
                if isinstance(value, list):
                    must_clauses.append({"terms": {key: value}})
                elif isinstance(value, str) and "*" in value:
                    must_clauses.append({"wildcard": {key: value}})
                else:
                    must_clauses.append({"term": {key: value}})

        return {"bool": {"must": must_clauses}}

    async def query_metrics(
        self,
        metric_names: list[str],
        time_range: TimeRange,
        filters: dict[str, Any] | None = None,
        group_by: list[str] | None = None,
        limit: int = 10000,
    ) -> QueryResult:
        """Query metric data from Elasticsearch."""
        if not self._client:
            raise RuntimeError("Not connected to Elasticsearch")

        combined_filters = filters.copy() if filters else {}
        combined_filters["metric_name"] = metric_names

        query = self._build_query(time_range, combined_filters)

        body: dict[str, Any] = {
            "query": query,
            "size": limit,
            "sort": [{"@timestamp": "asc"}],
        }

        if group_by:
            body["size"] = 0
            aggs: dict[str, Any] = {}
            for field in group_by:
                aggs[field] = {
                    "terms": {"field": field, "size": limit},
                    "aggs": {"avg_value": {"avg": {"field": "value"}}},
                }
            body["aggs"] = aggs

        start_time = time.perf_counter()
        response = await self._client.search(
            index=f"{self.index_prefix}-metrics-*",
            body=body,
        )
        query_time = (time.perf_counter() - start_time) * 1000

        if group_by:
            # Parse aggregation results
            rows = []
            for bucket in response["aggregations"][group_by[0]]["buckets"]:
                rows.append({
                    group_by[0]: bucket["key"],
                    "value": bucket["avg_value"]["value"],
                    "count": bucket["doc_count"],
                })
            df = pd.DataFrame(rows)
        else:
            hits = response["hits"]["hits"]
            rows = [hit["_source"] for hit in hits]
            df = pd.DataFrame(rows)

        return QueryResult(
            data=df,
            total_rows=response["hits"]["total"]["value"],
            query_time_ms=query_time,
        )

    async def query_logs(
        self,
        time_range: TimeRange,
        filters: dict[str, Any] | None = None,
        fields: list[str] | None = None,
        limit: int = 10000,
    ) -> QueryResult:
        """Query log data from Elasticsearch."""
        if not self._client:
            raise RuntimeError("Not connected to Elasticsearch")

        query = self._build_query(time_range, filters)

        body: dict[str, Any] = {
            "query": query,
            "size": limit,
            "sort": [{"@timestamp": "desc"}],
        }

        if fields:
            body["_source"] = fields

        start_time = time.perf_counter()
        response = await self._client.search(
            index=f"{self.index_prefix}-logs-*",
            body=body,
        )
        query_time = (time.perf_counter() - start_time) * 1000

        hits = response["hits"]["hits"]
        rows = [hit["_source"] for hit in hits]
        df = pd.DataFrame(rows)

        return QueryResult(
            data=df,
            total_rows=response["hits"]["total"]["value"],
            query_time_ms=query_time,
        )

    async def query_traces(
        self,
        time_range: TimeRange,
        service_names: list[str] | None = None,
        filters: dict[str, Any] | None = None,
        limit: int = 10000,
    ) -> QueryResult:
        """Query trace data from Elasticsearch."""
        if not self._client:
            raise RuntimeError("Not connected to Elasticsearch")

        combined_filters = filters.copy() if filters else {}
        if service_names:
            combined_filters["service.name"] = service_names

        query = self._build_query(time_range, combined_filters)

        body: dict[str, Any] = {
            "query": query,
            "size": limit,
            "sort": [{"@timestamp": "desc"}],
        }

        start_time = time.perf_counter()
        response = await self._client.search(
            index=f"{self.index_prefix}-traces-*",
            body=body,
        )
        query_time = (time.perf_counter() - start_time) * 1000

        hits = response["hits"]["hits"]
        rows = [hit["_source"] for hit in hits]
        df = pd.DataFrame(rows)

        return QueryResult(
            data=df,
            total_rows=response["hits"]["total"]["value"],
            query_time_ms=query_time,
        )

    async def query_custom(
        self,
        query: str,
        params: dict[str, Any] | None = None,
    ) -> QueryResult:
        """Execute a custom Elasticsearch query (expects JSON query body)."""
        if not self._client:
            raise RuntimeError("Not connected to Elasticsearch")

        import json
        body = json.loads(query)

        index = params.get("index", f"{self.index_prefix}-*") if params else f"{self.index_prefix}-*"

        start_time = time.perf_counter()
        response = await self._client.search(index=index, body=body)
        query_time = (time.perf_counter() - start_time) * 1000

        hits = response["hits"]["hits"]
        rows = [hit["_source"] for hit in hits]
        df = pd.DataFrame(rows)

        return QueryResult(
            data=df,
            total_rows=response["hits"]["total"]["value"],
            query_time_ms=query_time,
        )

    async def write_anomalies(
        self,
        anomalies: pd.DataFrame,
        job_id: str,
    ) -> int:
        """Write detected anomalies to Elasticsearch."""
        if not self._client:
            raise RuntimeError("Not connected to Elasticsearch")

        if anomalies.empty:
            return 0

        anomalies = anomalies.copy()
        anomalies["job_id"] = job_id
        if self.tenant_id:
            anomalies["tenant_id"] = self.tenant_id

        # Bulk index
        actions = []
        for _, row in anomalies.iterrows():
            actions.append({"index": {"_index": f"{self.index_prefix}-ml-anomalies"}})
            actions.append(row.to_dict())

        await self._client.bulk(operations=actions)

        logger.info(
            "Wrote anomalies to Elasticsearch",
            job_id=job_id,
            count=len(anomalies),
        )

        return len(anomalies)

    async def write_patterns(
        self,
        patterns: pd.DataFrame,
        job_id: str,
    ) -> int:
        """Write discovered log patterns to Elasticsearch."""
        if not self._client:
            raise RuntimeError("Not connected to Elasticsearch")

        if patterns.empty:
            return 0

        patterns = patterns.copy()
        patterns["job_id"] = job_id
        if self.tenant_id:
            patterns["tenant_id"] = self.tenant_id

        actions = []
        for _, row in patterns.iterrows():
            actions.append({"index": {"_index": f"{self.index_prefix}-ml-patterns"}})
            actions.append(row.to_dict())

        await self._client.bulk(operations=actions)

        logger.info(
            "Wrote log patterns to Elasticsearch",
            job_id=job_id,
            count=len(patterns),
        )

        return len(patterns)
