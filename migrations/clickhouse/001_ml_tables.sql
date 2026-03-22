-- ML Anomalies table
-- Stores detected anomalies from all ML jobs
CREATE TABLE IF NOT EXISTS ml_anomalies (
    id UUID DEFAULT generateUUIDv4(),
    tenant_id String,
    job_id String,
    timestamp DateTime64(3),

    -- Entity information
    entity_id String,
    entity_type LowCardinality(String),

    -- Anomaly details
    metric_name String,
    value Float64,
    anomaly_score Float64,
    severity LowCardinality(String),  -- low, medium, high, critical
    anomaly_type LowCardinality(String),  -- metric, log, trace, etc.

    -- Context
    expected_value Nullable(Float64),
    lower_bound Nullable(Float64),
    upper_bound Nullable(Float64),
    context String DEFAULT '{}',  -- JSON additional context

    -- Metadata
    created_at DateTime64(3) DEFAULT now64(3),

    INDEX idx_tenant tenant_id TYPE bloom_filter GRANULARITY 1,
    INDEX idx_entity entity_id TYPE bloom_filter GRANULARITY 1,
    INDEX idx_severity severity TYPE set(4) GRANULARITY 1,
    INDEX idx_score anomaly_score TYPE minmax GRANULARITY 1
)
ENGINE = MergeTree()
PARTITION BY toYYYYMM(timestamp)
ORDER BY (tenant_id, entity_type, entity_id, timestamp)
TTL timestamp + INTERVAL 90 DAY
SETTINGS index_granularity = 8192;


-- ML Log Patterns table
-- Stores discovered log patterns from Drain and HDBSCAN
CREATE TABLE IF NOT EXISTS ml_log_patterns (
    id UUID DEFAULT generateUUIDv4(),
    tenant_id String,
    job_id String,

    -- Pattern identification
    pattern_id String,
    cluster_id Nullable(Int32),

    -- Pattern details
    pattern_template String,
    count UInt64,
    first_seen DateTime64(3),
    last_seen DateTime64(3),

    -- Metadata
    parameters Array(String) DEFAULT [],
    is_new UInt8 DEFAULT 0,
    category Nullable(String),

    created_at DateTime64(3) DEFAULT now64(3),

    INDEX idx_tenant tenant_id TYPE bloom_filter GRANULARITY 1,
    INDEX idx_pattern pattern_id TYPE bloom_filter GRANULARITY 1
)
ENGINE = ReplacingMergeTree(created_at)
PARTITION BY toYYYYMM(first_seen)
ORDER BY (tenant_id, pattern_id)
TTL first_seen + INTERVAL 180 DAY
SETTINGS index_granularity = 8192;


-- ML Models metadata table
-- Tracks trained models for reuse
CREATE TABLE IF NOT EXISTS ml_models (
    id UUID DEFAULT generateUUIDv4(),
    tenant_id String,

    -- Model identification
    model_id String,
    model_type LowCardinality(String),  -- isolation_forest, drain, hdbscan, prophet
    name String,
    version String DEFAULT '1.0.0',

    -- Training info
    trained_at DateTime64(3),
    training_samples UInt64,
    training_duration_ms UInt64,

    -- Model parameters (JSON)
    parameters String DEFAULT '{}',

    -- Storage
    model_path String,
    model_size_bytes UInt64,

    -- Status
    status LowCardinality(String) DEFAULT 'active',  -- active, deprecated, archived

    -- Metadata
    metrics String DEFAULT '{}',  -- JSON with model performance metrics
    created_at DateTime64(3) DEFAULT now64(3),
    updated_at DateTime64(3) DEFAULT now64(3),

    INDEX idx_tenant tenant_id TYPE bloom_filter GRANULARITY 1,
    INDEX idx_type model_type TYPE set(10) GRANULARITY 1
)
ENGINE = ReplacingMergeTree(updated_at)
ORDER BY (tenant_id, model_type, model_id)
SETTINGS index_granularity = 8192;


-- ML Jobs history table
-- Tracks all job executions
CREATE TABLE IF NOT EXISTS ml_job_history (
    id UUID DEFAULT generateUUIDv4(),
    tenant_id String,
    job_id String,

    -- Job details
    job_type LowCardinality(String),
    name String,

    -- Execution
    status LowCardinality(String),  -- pending, running, completed, failed, cancelled
    started_at DateTime64(3),
    completed_at Nullable(DateTime64(3)),
    duration_ms Nullable(UInt64),

    -- Results
    records_processed UInt64 DEFAULT 0,
    anomalies_found UInt64 DEFAULT 0,
    patterns_found UInt64 DEFAULT 0,
    results_written UInt64 DEFAULT 0,

    -- Configuration (JSON)
    config String DEFAULT '{}',

    -- Error handling
    error_message Nullable(String),
    retry_count UInt8 DEFAULT 0,

    -- Model reference
    model_path Nullable(String),

    created_at DateTime64(3) DEFAULT now64(3),

    INDEX idx_tenant tenant_id TYPE bloom_filter GRANULARITY 1,
    INDEX idx_status status TYPE set(5) GRANULARITY 1,
    INDEX idx_type job_type TYPE set(20) GRANULARITY 1
)
ENGINE = MergeTree()
PARTITION BY toYYYYMM(started_at)
ORDER BY (tenant_id, job_type, started_at)
TTL started_at + INTERVAL 365 DAY
SETTINGS index_granularity = 8192;


-- Materialized view for anomaly aggregates
CREATE MATERIALIZED VIEW IF NOT EXISTS ml_anomaly_stats_mv
ENGINE = SummingMergeTree()
PARTITION BY toYYYYMM(day)
ORDER BY (tenant_id, entity_type, severity, day)
AS SELECT
    tenant_id,
    entity_type,
    severity,
    toDate(timestamp) AS day,
    count() AS anomaly_count,
    avg(anomaly_score) AS avg_score,
    max(anomaly_score) AS max_score
FROM ml_anomalies
GROUP BY tenant_id, entity_type, severity, day;
