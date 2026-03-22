"""Shared fixtures for tracix-ml tests."""

import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timezone, timedelta


@pytest.fixture
def sample_metric_data() -> pd.DataFrame:
    """Generate sample metric data with some anomalies."""
    np.random.seed(42)
    n_normal = 200
    n_anomalous = 10
    n_total = n_normal + n_anomalous

    now = datetime.now(timezone.utc)
    timestamps = [now - timedelta(minutes=i) for i in range(n_total)]

    # Normal data
    cpu = np.concatenate([
        np.random.normal(50, 10, n_normal),
        np.random.normal(95, 2, n_anomalous),  # Anomalous spikes
    ])
    memory = np.concatenate([
        np.random.normal(60, 8, n_normal),
        np.random.normal(98, 1, n_anomalous),  # Anomalous spikes
    ])

    return pd.DataFrame({
        "timestamp": timestamps,
        "entity_id": ["host-1"] * n_total,
        "entity_type": ["metric"] * n_total,
        "metric_name": ["system.cpu"] * n_total,
        "value": cpu,
        "cpu_percent": cpu,
        "memory_percent": memory,
        "host": ["host-1"] * n_total,
    })


@pytest.fixture
def sample_log_data() -> pd.DataFrame:
    """Generate sample log data with repeating patterns."""
    logs = []
    now = datetime.now(timezone.utc)

    templates = [
        "Connection established from {ip} port {port}",
        "User {user} logged in successfully",
        "Request to {path} completed in {ms}ms",
        "Error processing request: timeout after {sec}s",
        "Database query executed in {ms}ms",
    ]

    for i in range(200):
        template_idx = i % len(templates)
        template = templates[template_idx]

        if template_idx == 0:
            msg = f"Connection established from 192.168.1.{i % 256} port {8000 + i % 100}"
        elif template_idx == 1:
            msg = f"User user_{i % 10} logged in successfully"
        elif template_idx == 2:
            msg = f"Request to /api/v1/resource/{i} completed in {10 + i % 50}ms"
        elif template_idx == 3:
            msg = f"Error processing request: timeout after {1 + i % 5}s"
        else:
            msg = f"Database query executed in {5 + i % 100}ms"

        logs.append({
            "timestamp": now - timedelta(seconds=i),
            "message": msg,
            "level": "ERROR" if template_idx == 3 else "INFO",
            "service": "api-gateway",
        })

    # Add a few anomalous/unique logs
    for i in range(5):
        logs.append({
            "timestamp": now - timedelta(seconds=200 + i),
            "message": f"CRITICAL: Disk space below threshold on volume /data{i}",
            "level": "CRITICAL",
            "service": "api-gateway",
        })

    return pd.DataFrame(logs)


@pytest.fixture
def sample_trace_data() -> pd.DataFrame:
    """Generate sample trace/span data."""
    np.random.seed(42)
    n = 100
    now = datetime.now(timezone.utc)

    durations_ms = np.concatenate([
        np.random.lognormal(3, 0.5, n - 5),  # Normal latencies
        np.array([5000, 8000, 12000, 15000, 20000]),  # Anomalous latencies
    ])

    return pd.DataFrame({
        "timestamp": [now - timedelta(seconds=i) for i in range(n)],
        "trace_id": [f"trace-{i:04d}" for i in range(n)],
        "service_name": ["payment-service"] * n,
        "operation_name": ["POST /charge"] * n,
        "duration_ns": (durations_ms * 1_000_000).astype(int),
        "value": durations_ms,
        "entity_id": ["payment-service"] * n,
        "entity_type": ["trace"] * n,
    })
