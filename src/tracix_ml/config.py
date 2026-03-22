"""Configuration management for Tracix ML service."""

from enum import Enum
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class BackendType(str, Enum):
    """Supported data backend types."""
    CLICKHOUSE = "clickhouse"
    ELASTICSEARCH = "elasticsearch"


class LogLevel(str, Enum):
    """Log levels."""
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="TRACIX_ML_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Service
    service_name: str = "tracix-ml"
    environment: str = "development"
    log_level: LogLevel = LogLevel.INFO
    debug: bool = False

    # API Server
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4

    # Backend Configuration
    backend_type: BackendType = BackendType.CLICKHOUSE

    # ClickHouse
    clickhouse_host: str = "localhost"
    clickhouse_port: int = 8123
    clickhouse_database: str = "tracix"
    clickhouse_user: str = "default"
    clickhouse_password: str = ""
    clickhouse_secure: bool = False

    # Elasticsearch
    elasticsearch_hosts: list[str] = Field(default_factory=lambda: ["http://localhost:9200"])
    elasticsearch_user: str = ""
    elasticsearch_password: str = ""
    elasticsearch_api_key: str = ""
    elasticsearch_verify_certs: bool = True
    elasticsearch_index_prefix: str = "tracix"

    # Redis (for Celery)
    redis_url: str = "redis://localhost:6379/0"

    # Job Configuration
    job_timeout_seconds: int = 3600  # 1 hour default
    job_max_retries: int = 3
    job_result_ttl_seconds: int = 86400  # 24 hours

    # ML Configuration
    ml_batch_size: int = 10000
    ml_max_memory_mb: int = 4096
    ml_model_cache_dir: str = "/tmp/tracix-ml/models"

    # Tenant Isolation
    tenant_id: str | None = None  # Set per-deployment

    @field_validator("elasticsearch_hosts", mode="before")
    @classmethod
    def parse_es_hosts(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            return [h.strip() for h in v.split(",")]
        return v


settings = Settings()
