CREATE TABLE IF NOT EXISTS requests (
    id UUID PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    api_key_hash TEXT NOT NULL,
    model_alias TEXT NOT NULL,
    provider TEXT NOT NULL,
    upstream_model TEXT NOT NULL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    cost_usd DOUBLE PRECISION,
    latency_ms BIGINT NOT NULL,
    ttft_ms BIGINT,
    status INTEGER NOT NULL,
    error_type TEXT,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    fallback_used BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_requests_api_key_created
    ON requests (api_key_hash, created_at DESC);
