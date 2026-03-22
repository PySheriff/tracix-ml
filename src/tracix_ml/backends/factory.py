"""Factory for creating data backend instances."""

from tracix_ml.backends.base import DataBackend
from tracix_ml.backends.clickhouse import ClickHouseBackend
from tracix_ml.backends.elasticsearch import ElasticsearchBackend
from tracix_ml.config import BackendType, settings


def create_backend(
    backend_type: BackendType | None = None,
    **kwargs,
) -> DataBackend:
    """
    Create a data backend instance based on configuration.

    Args:
        backend_type: Override the default backend type from settings
        **kwargs: Additional arguments passed to the backend constructor

    Returns:
        DataBackend instance
    """
    effective_type = backend_type or settings.backend_type

    if effective_type == BackendType.CLICKHOUSE:
        return ClickHouseBackend(**kwargs)
    elif effective_type == BackendType.ELASTICSEARCH:
        return ElasticsearchBackend(**kwargs)
    else:
        raise ValueError(f"Unsupported backend type: {effective_type}")
