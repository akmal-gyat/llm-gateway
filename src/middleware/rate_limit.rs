use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use axum::extract::{Request, State};
use axum::middleware::Next;
use axum::response::Response;
use tokio::sync::Mutex;

use crate::error::ApiError;
use crate::middleware::auth::AuthContext;

/// Single-instance in-memory token bucket rate limiter keyed by `api_key_hash`.
/// State resets when the gateway restarts.
#[derive(Clone)]
pub struct RateLimiter {
    capacity: f64,
    refill_per_sec: f64,
    buckets: Arc<Mutex<HashMap<String, Bucket>>>,
}

#[derive(Debug, Clone)]
struct Bucket {
    tokens: f64,
    last_refill: Instant,
}

impl RateLimiter {
    pub fn new(requests_per_minute: u32) -> Self {
        let cap = f64::from(requests_per_minute.max(1));
        Self {
            capacity: cap,
            refill_per_sec: cap / 60.0,
            buckets: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub async fn allow(&self, api_key_hash: &str) -> Result<(), u64> {
        let now = Instant::now();
        let mut map = self.buckets.lock().await;
        let bucket = map.entry(api_key_hash.to_string()).or_insert(Bucket {
            tokens: self.capacity,
            last_refill: now,
        });

        let elapsed = now.duration_since(bucket.last_refill).as_secs_f64();
        if elapsed > 0.0 {
            bucket.tokens = (bucket.tokens + elapsed * self.refill_per_sec).min(self.capacity);
            bucket.last_refill = now;
        }

        if bucket.tokens >= 1.0 {
            bucket.tokens -= 1.0;
            Ok(())
        } else {
            let needed = 1.0 - bucket.tokens;
            let wait_secs = (needed / self.refill_per_sec).ceil().max(1.0) as u64;
            Err(wait_secs)
        }
    }
}

/// Axum middleware enforcing the per-API-key rate limit (runs after `require_bearer_auth`).
pub async fn enforce_rate_limit(
    State(limiter): State<RateLimiter>,
    req: Request,
    next: Next,
) -> Result<Response, ApiError> {
    let auth = req.extensions().get::<AuthContext>().cloned();
    let (api_key_hash, request_id) = match auth {
        Some(ctx) => (ctx.api_key_hash, ctx.request_id),
        None => {
            return Err(ApiError::unauthorized(
                "Missing authentication context",
                "unknown",
            ));
        }
    };

    if let Err(wait_secs) = limiter.allow(&api_key_hash).await {
        return Err(ApiError::rate_limited_with_retry_after(
            "Rate limit exceeded for this API key",
            request_id,
            Some(wait_secs),
        ));
    }

    Ok(next.run(req).await)
}
