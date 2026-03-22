# Tracix ML

Anomaly detection and log analysis service for the Tracix observability platform.

## Features

- **Anomaly Detection**: Isolation Forest, Local Outlier Factor (LOF), and ensemble methods
- **Log Pattern Analysis**: Drain3-based log parsing for pattern extraction
- **Log Categorization**: HDBSCAN clustering for automatic log categorization
- **Time Series Analysis**: Prophet-based forecasting and anomaly detection
- **Prebuilt Jobs**: Out-of-the-box ML jobs for common use cases

## Installation

```bash
pip install tracix-ml
```

## Quick Start

```bash
# Start the API server
tracix-ml server

# Run a prebuilt job
tracix-ml run log-pattern-analysis --lookback-hours 24
```

## Configuration

Set environment variables or use a `.env` file:

```bash
TRACIX_ML_HOST=0.0.0.0
TRACIX_ML_PORT=8000
TRACIX_ML_BACKEND=clickhouse
CLICKHOUSE_HOST=localhost
CLICKHOUSE_PORT=8123
```

## API

- `GET /health/live` - Liveness probe
- `GET /health/ready` - Readiness probe
- `GET /api/v1/jobs/prebuilt` - List prebuilt jobs
- `POST /api/v1/jobs` - Create and run a job
- `GET /api/v1/jobs/{job_id}` - Get job status

## License

Apache-2.0
