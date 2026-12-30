use std::sync::Arc;

use sqlx::{PgPool, Row};
use tokio::sync::Mutex;
use tracing::{error, info};
use uuid::Uuid;

use crate::routes::stats::StatsResponse;

/// Record written to the `requests` table for every handled chat completion request.
#[derive(Debug, Clone)]
pub struct UsageRecord {
    pub id: Uuid,
    pub api_key_hash: String,
    pub model_alias: String,
    pub provider: String,
    pub upstream_model: String,
    pub prompt_tokens: Option<i32>,
    pub completion_tokens: Option<i32>,
    pub cost_usd: Option<f64>,
    pub latency_ms: i64,
    pub ttft_ms: Option<i64>,
    pub status: i32,
    pub error_type: Option<String>,
    pub cache_hit: bool,
    pub fallback_used: bool,
}

/// Computes estimated USD cost from token counts and configured prices per 1M tokens.
/// Returns `None` if either price or token count is unknown.
pub fn estimate_cost_usd(
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
    input_price_per_1m_usd: Option<f64>,
    output_price_per_1m_usd: Option<f64>,
) -> Option<f64> {
    let (pt, ct, ip, op) = (
        prompt_tokens?,
        completion_tokens?,
        input_price_per_1m_usd?,
        output_price_per_1m_usd?,
    );
    let input_cost = (f64::from(pt) / 1_000_000.0) * ip;
    let output_cost = (f64::from(ct) / 1_000_000.0) * op;
    Some(input_cost + output_cost)
}

/// Computes `StatsResponse` from an in-memory slice of records scoped to `api_key_hash`.
/// Keeps `total_cost_usd` as `None` when no records have a known cost so unknown costs
/// never look like `0.0`.
pub fn compute_stats_for_key(records: &[UsageRecord], api_key_hash: &str) -> StatsResponse {
    let scoped: Vec<&UsageRecord> = records
        .iter()
        .filter(|r| r.api_key_hash == api_key_hash)
        .collect();

    if scoped.is_empty() {
        return StatsResponse {
            total_requests: 0,
            total_cost_usd: None,
            unknown_cost_requests: 0,
            p50_latency_ms: 0.0,
            p95_latency_ms: 0.0,
            error_rate: 0.0,
            cache_hit_rate: 0.0,
        };
    }

    let total_requests = scoped.len() as i64;
    let mut known_cost_sum = 0.0;
    let mut known_cost_count = 0i64;
    let mut unknown_cost_requests = 0i64;
    let mut error_count = 0i64;
    let mut cache_hit_count = 0i64;
    let mut latencies: Vec<f64> = Vec::with_capacity(scoped.len());

    for r in scoped {
        match r.cost_usd {
            Some(c) => {
                known_cost_sum += c;
                known_cost_count += 1;
            }
            None => unknown_cost_requests += 1,
        }
        if r.status >= 400 {
            error_count += 1;
        }
        if r.cache_hit {
            cache_hit_count += 1;
        }
        latencies.push(r.latency_ms as f64);
    }

    latencies.sort_by(|a, b| a.total_cmp(b));

    let total_cost_usd = if known_cost_count > 0 {
        Some(known_cost_sum)
    } else {
        None
    };

    StatsResponse {
        total_requests,
        total_cost_usd,
        unknown_cost_requests,
        p50_latency_ms: percentile(&latencies, 0.50),
        p95_latency_ms: percentile(&latencies, 0.95),
        error_rate: error_count as f64 / total_requests as f64,
        cache_hit_rate: cache_hit_count as f64 / total_requests as f64,
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = p * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Usage logger backed by PostgreSQL, or optional in-memory storage for tests without a DB.
#[derive(Clone, Default)]
pub struct UsageLogger {
    pool: Option<PgPool>,
    memory: Option<Arc<Mutex<Vec<UsageRecord>>>>,
}

impl UsageLogger {
    pub fn new(pool: Option<PgPool>) -> Self {
        Self { pool, memory: None }
    }

    pub fn noop() -> Self {
        Self {
            pool: None,
            memory: None,
        }
    }

    /// Creates an in-memory logger for tests without requiring PostgreSQL.
    pub fn in_memory() -> Self {
        Self {
            pool: None,
            memory: Some(Arc::new(Mutex::new(Vec::new()))),
        }
    }

    pub fn has_db(&self) -> bool {
        self.pool.is_some()
    }

    pub async fn records(&self) -> Vec<UsageRecord> {
        match &self.memory {
            Some(buf) => buf.lock().await.clone(),
            None => Vec::new(),
        }
    }

    pub async fn log(&self, record: UsageRecord) {
        // Never log prompt contents or plaintext API keys.
        info!(
            request_id = %record.id,
            api_key_hash = %record.api_key_hash,
            model_alias = %record.model_alias,
            provider = %record.provider,
            upstream_model = %record.upstream_model,
            prompt_tokens = ?record.prompt_tokens,
            completion_tokens = ?record.completion_tokens,
            cost_usd = ?record.cost_usd,
            latency_ms = record.latency_ms,
            ttft_ms = ?record.ttft_ms,
            status = record.status,
            error_type = ?record.error_type,
            cache_hit = record.cache_hit,
            fallback_used = record.fallback_used,
            "usage recorded"
        );

        if let Some(buf) = &self.memory {
            buf.lock().await.push(record.clone());
        }

        let Some(pool) = &self.pool else {
            return;
        };

        let result = sqlx::query(
            r#"
            INSERT INTO requests (
                id, api_key_hash, model_alias, provider, upstream_model,
                prompt_tokens, completion_tokens, cost_usd, latency_ms, ttft_ms,
                status, error_type, cache_hit, fallback_used
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
            "#,
        )
        .bind(record.id)
        .bind(&record.api_key_hash)
        .bind(&record.model_alias)
        .bind(&record.provider)
        .bind(&record.upstream_model)
        .bind(record.prompt_tokens)
        .bind(record.completion_tokens)
        .bind(record.cost_usd)
        .bind(record.latency_ms)
        .bind(record.ttft_ms)
        .bind(record.status)
        .bind(record.error_type.as_deref())
        .bind(record.cache_hit)
        .bind(record.fallback_used)
        .execute(pool)
        .await;

        if let Err(err) = result {
            error!(request_id = %record.id, "failed to insert usage record: {err}");
        }
    }

    /// Queries usage statistics scoped to a single `api_key_hash`.
    /// `total_cost_usd` is `None` when no requests have a known cost.
    pub async fn stats_for_key(&self, api_key_hash: &str) -> Result<StatsResponse, String> {
        if let Some(buf) = &self.memory {
            let guard = buf.lock().await;
            return Ok(compute_stats_for_key(&guard, api_key_hash));
        }

        let Some(pool) = &self.pool else {
            return Ok(StatsResponse {
                total_requests: 0,
                total_cost_usd: None,
                unknown_cost_requests: 0,
                p50_latency_ms: 0.0,
                p95_latency_ms: 0.0,
                error_rate: 0.0,
                cache_hit_rate: 0.0,
            });
        };

        let row = sqlx::query(
            r#"
            SELECT
                COUNT(*)::BIGINT AS total_requests,
                SUM(cost_usd)::DOUBLE PRECISION AS total_cost_usd,
                COUNT(*) FILTER (WHERE cost_usd IS NULL)::BIGINT AS unknown_cost_requests,
                COALESCE(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY latency_ms), 0.0)::DOUBLE PRECISION AS p50_latency_ms,
                COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms), 0.0)::DOUBLE PRECISION AS p95_latency_ms,
                COALESCE(AVG(CASE WHEN status >= 400 THEN 1.0 ELSE 0.0 END), 0.0)::DOUBLE PRECISION AS error_rate,
                COALESCE(AVG(CASE WHEN cache_hit THEN 1.0 ELSE 0.0 END), 0.0)::DOUBLE PRECISION AS cache_hit_rate
            FROM requests
            WHERE api_key_hash = $1
            "#,
        )
        .bind(api_key_hash)
        .fetch_one(pool)
        .await
        .map_err(|e| format!("failed to query stats: {e}"))?;

        Ok(StatsResponse {
            total_requests: row.try_get("total_requests").unwrap_or(0),
            total_cost_usd: row.try_get("total_cost_usd").ok().flatten(),
            unknown_cost_requests: row.try_get("unknown_cost_requests").unwrap_or(0),
            p50_latency_ms: row.try_get("p50_latency_ms").unwrap_or(0.0),
            p95_latency_ms: row.try_get("p95_latency_ms").unwrap_or(0.0),
            error_rate: row.try_get("error_rate").unwrap_or(0.0),
            cache_hit_rate: row.try_get("cache_hit_rate").unwrap_or(0.0),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_cost_returns_none_when_price_missing() {
        assert_eq!(
            estimate_cost_usd(Some(100), Some(200), None, Some(1.0)),
            None
        );
        assert_eq!(
            estimate_cost_usd(Some(100), Some(200), Some(1.0), None),
            None
        );
    }

    #[test]
    fn estimate_cost_calculates_correctly() {
        let cost = estimate_cost_usd(Some(1_000_000), Some(500_000), Some(1.0), Some(2.0));
        assert_eq!(cost, Some(2.0));
    }

    #[test]
    fn stats_handles_null_cost_and_isolation() {
        let records = vec![
            UsageRecord {
                id: Uuid::new_v4(),
                api_key_hash: "key_a".to_string(),
                model_alias: "fast".to_string(),
                provider: "mock".to_string(),
                upstream_model: "m1".to_string(),
                prompt_tokens: Some(10),
                completion_tokens: Some(10),
                cost_usd: Some(0.5),
                latency_ms: 100,
                ttft_ms: None,
                status: 200,
                error_type: None,
                cache_hit: false,
                fallback_used: false,
            },
            UsageRecord {
                id: Uuid::new_v4(),
                api_key_hash: "key_a".to_string(),
                model_alias: "local".to_string(),
                provider: "ollama".to_string(),
                upstream_model: "llama3.2:1b".to_string(),
                prompt_tokens: Some(10),
                completion_tokens: Some(10),
                cost_usd: None,
                latency_ms: 200,
                ttft_ms: None,
                status: 500,
                error_type: Some("provider_error".to_string()),
                cache_hit: false,
                fallback_used: false,
            },
            UsageRecord {
                id: Uuid::new_v4(),
                api_key_hash: "key_b".to_string(),
                model_alias: "fast".to_string(),
                provider: "mock".to_string(),
                upstream_model: "m1".to_string(),
                prompt_tokens: Some(10),
                completion_tokens: Some(10),
                cost_usd: Some(99.0),
                latency_ms: 9999,
                ttft_ms: None,
                status: 200,
                error_type: None,
                cache_hit: true,
                fallback_used: false,
            },
        ];

        let stats_a = compute_stats_for_key(&records, "key_a");
        assert_eq!(stats_a.total_requests, 2);
        assert_eq!(stats_a.total_cost_usd, Some(0.5));
        assert_eq!(stats_a.unknown_cost_requests, 1);
        assert_eq!(stats_a.p50_latency_ms, 150.0);
        assert_eq!(stats_a.p95_latency_ms, 195.0);
        assert_eq!(stats_a.error_rate, 0.5);
        assert_eq!(stats_a.cache_hit_rate, 0.0);

        // If all requests for a key have unknown cost, total_cost_usd must be None (not 0.0).
        let only_null = vec![UsageRecord {
            api_key_hash: "key_c".to_string(),
            cost_usd: None,
            ..records[1].clone()
        }];
        let stats_c = compute_stats_for_key(&only_null, "key_c");
        assert_eq!(stats_c.total_cost_usd, None);
        assert_eq!(stats_c.unknown_cost_requests, 1);
    }
}
