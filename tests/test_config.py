"""Tests for configuration management."""

import os
from unittest.mock import patch

import pytest

from tracix_ml.config import Settings, BackendType, LogLevel


class TestSettings:
    """Tests for Settings configuration."""

    def test_default_settings(self):
        settings = Settings()
        assert settings.service_name == "tracix-ml"
        assert settings.environment == "development"
        assert settings.log_level == LogLevel.INFO
        assert settings.debug is False
        assert settings.port == 8000
        assert settings.backend_type == BackendType.CLICKHOUSE

    def test_clickhouse_defaults(self):
        settings = Settings()
        assert settings.clickhouse_host == "localhost"
        assert settings.clickhouse_port == 8123
        assert settings.clickhouse_database == "tracix"
        assert settings.clickhouse_user == "default"
        assert settings.clickhouse_password == ""

    def test_elasticsearch_defaults(self):
        settings = Settings()
        assert settings.elasticsearch_hosts == ["http://localhost:9200"]
        assert settings.elasticsearch_index_prefix == "tracix"

    def test_redis_defaults(self):
        settings = Settings()
        assert settings.redis_url == "redis://localhost:6379/0"

    def test_job_defaults(self):
        settings = Settings()
        assert settings.job_timeout_seconds == 3600
        assert settings.job_max_retries == 3
        assert settings.job_result_ttl_seconds == 86400

    def test_ml_defaults(self):
        settings = Settings()
        assert settings.ml_batch_size == 10000
        assert settings.ml_max_memory_mb == 4096
        assert settings.ml_model_cache_dir == "/tmp/tracix-ml/models"

    @patch.dict(os.environ, {"TRACIX_ML_BACKEND_TYPE": "elasticsearch"})
    def test_env_override_backend(self):
        settings = Settings()
        assert settings.backend_type == BackendType.ELASTICSEARCH

    @patch.dict(os.environ, {"TRACIX_ML_PORT": "9000"})
    def test_env_override_port(self):
        settings = Settings()
        assert settings.port == 9000

    @patch.dict(os.environ, {"TRACIX_ML_DEBUG": "true"})
    def test_env_override_debug(self):
        settings = Settings()
        assert settings.debug is True

    def test_parse_es_hosts_string(self):
        hosts = Settings.parse_es_hosts("http://host1:9200,http://host2:9200")
        assert hosts == ["http://host1:9200", "http://host2:9200"]

    def test_parse_es_hosts_list(self):
        hosts = Settings.parse_es_hosts(["http://host1:9200"])
        assert hosts == ["http://host1:9200"]

    def test_backend_type_enum(self):
        assert BackendType.CLICKHOUSE.value == "clickhouse"
        assert BackendType.ELASTICSEARCH.value == "elasticsearch"

    def test_log_level_enum(self):
        assert LogLevel.DEBUG.value == "debug"
        assert LogLevel.INFO.value == "info"
        assert LogLevel.WARNING.value == "warning"
        assert LogLevel.ERROR.value == "error"
