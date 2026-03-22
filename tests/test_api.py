"""Tests for the FastAPI endpoints."""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from datetime import datetime, timezone

from fastapi.testclient import TestClient

from tracix_ml.api.app import create_app
from tracix_ml.jobs.types import JobType, JobStatus


@pytest.fixture
def client():
    """Create a test client with mocked backend."""
    app = create_app()

    # Mock the backend on app state
    mock_backend = AsyncMock()
    mock_backend.health_check = AsyncMock(return_value=True)
    app.state.backend = mock_backend

    return TestClient(app, raise_server_exceptions=False)


class TestHealthEndpoints:
    """Tests for health check endpoints."""

    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "tracix-ml"
        assert data["version"] == "0.1.0"
        assert data["backend_healthy"] is True

    def test_health_check_degraded(self):
        app = create_app()
        mock_backend = AsyncMock()
        mock_backend.health_check = AsyncMock(return_value=False)
        app.state.backend = mock_backend

        with TestClient(app, raise_server_exceptions=False) as c:
            response = c.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "degraded"
            assert data["backend_healthy"] is False

    def test_liveness(self, client):
        response = client.get("/health/live")
        assert response.status_code == 200
        assert response.json() == {"status": "alive"}

    def test_readiness_healthy(self, client):
        response = client.get("/health/ready")
        assert response.status_code == 200
        assert response.json() == {"status": "ready"}

    def test_readiness_not_ready(self):
        app = create_app()
        mock_backend = AsyncMock()
        mock_backend.health_check = AsyncMock(return_value=False)
        app.state.backend = mock_backend

        with TestClient(app, raise_server_exceptions=False) as c:
            response = c.get("/health/ready")
            assert response.status_code == 200
            assert response.json() == {"status": "not ready"}


class TestJobsEndpoints:
    """Tests for job management endpoints."""

    def test_list_prebuilt_jobs(self, client):
        response = client.get("/api/v1/jobs/prebuilt")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) >= 8

        # Check structure of first job
        job = data[0]
        assert "job_type" in job
        assert "name" in job
        assert "description" in job
        assert "category" in job
        assert "tags" in job
        assert "default_lookback_hours" in job
        assert "default_model_params" in job

    def test_list_prebuilt_jobs_by_category(self, client):
        response = client.get("/api/v1/jobs/prebuilt?category=logs")
        assert response.status_code == 200
        data = response.json()
        assert all(j["category"] == "logs" for j in data)

    def test_list_prebuilt_jobs_by_tag(self, client):
        response = client.get("/api/v1/jobs/prebuilt?tag=anomaly")
        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 1
        assert all("anomaly" in j["tags"] for j in data)

    def test_list_categories(self, client):
        response = client.get("/api/v1/jobs/prebuilt/categories")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert "logs" in data
        assert "metrics" in data
        assert "traces" in data

    def test_create_job_async(self, client):
        with patch("tracix_ml.api.routers.jobs.execute_job_task") as mock_task:
            mock_result = MagicMock()
            mock_result.id = "task-abc-123"
            mock_task.delay.return_value = mock_result

            response = client.post("/api/v1/jobs", json={
                "job_type": "metric_anomaly_detection",
                "name": "Test Anomaly Detection",
                "lookback_hours": 12,
                "metric_names": ["cpu_percent"],
                "async_execution": True,
            })

            assert response.status_code == 200
            data = response.json()
            assert data["job_id"] == "task-abc-123"
            assert data["status"] == "pending"
            assert data["job_type"] == "metric_anomaly_detection"
            mock_task.delay.assert_called_once()

    def test_run_prebuilt_job(self, client):
        with patch("tracix_ml.api.routers.jobs.execute_job_task") as mock_task:
            mock_result = MagicMock()
            mock_result.id = "task-xyz-456"
            mock_task.delay.return_value = mock_result

            response = client.post(
                "/api/v1/jobs/prebuilt/metric_anomaly_detection?async_execution=true"
            )

            assert response.status_code == 200
            data = response.json()
            assert data["job_id"] == "task-xyz-456"
            assert data["status"] == "pending"

    def test_run_prebuilt_job_not_found(self, client):
        with patch("tracix_ml.api.routers.jobs.execute_job_task"):
            response = client.post("/api/v1/jobs/prebuilt/custom")
            assert response.status_code == 404

    def test_get_job_status_pending(self, client):
        mock_result = MagicMock()
        mock_result.state = "PENDING"
        mock_result.ready.return_value = False
        mock_result.failed.return_value = False
        mock_result.result = None

        with patch("tracix_ml.tasks.celery_app.celery_app") as mock_celery:
            mock_celery.AsyncResult.return_value = mock_result

            response = client.get("/api/v1/jobs/test-job-id")
            assert response.status_code == 200
            data = response.json()
            assert data["job_id"] == "test-job-id"
            assert data["status"] == "pending"

    def test_get_job_status_completed(self, client):
        mock_result = MagicMock()
        mock_result.state = "SUCCESS"
        mock_result.ready.return_value = True
        mock_result.failed.return_value = False
        mock_result.result = {
            "job_type": "metric_anomaly_detection",
            "name": "Test",
            "started_at": "2024-01-01T00:00:00",
            "completed_at": "2024-01-01T00:05:00",
            "anomalies_found": 5,
            "patterns_found": 0,
            "records_processed": 1000,
            "error_message": None,
        }

        import tracix_ml.tasks
        with patch.object(tracix_ml.tasks.celery_app, "AsyncResult", return_value=mock_result):
            response = client.get("/api/v1/jobs/test-job-id")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "completed"
            assert data["anomalies_found"] == 5
            assert data["records_processed"] == 1000

    def test_cancel_job(self, client):
        import tracix_ml.tasks
        with patch.object(tracix_ml.tasks.celery_app, "control") as mock_control:
            response = client.delete("/api/v1/jobs/test-job-id")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "cancelled"
            assert data["job_id"] == "test-job-id"
            mock_control.revoke.assert_called_once_with(
                "test-job-id", terminate=True
            )
