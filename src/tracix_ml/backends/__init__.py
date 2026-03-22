"""Data backend adapters for ClickHouse and Elasticsearch."""

from tracix_ml.backends.base import DataBackend, QueryResult
from tracix_ml.backends.factory import create_backend

__all__ = ["DataBackend", "QueryResult", "create_backend"]
