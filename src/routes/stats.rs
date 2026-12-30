use axum::Json;
use axum::extract::{Extension, State};
use serde::Serialize;

use crate::AppState;
use crate::error::ApiError;
use crate::middleware::auth::AuthContext;

/// Per-API-key usage statistics returned by `GET /v1/stats`.
///
/// `total_cost_usd` is `None` (`null` in JSON) when no requests have a known cost,
/// so unknown costs never appear as `$0.00`. When some requests have unknown cost,
/// `total_cost_usd` sums only the known ones and `unknown_cost_requests` reports how
/// many requests were excluded from the sum.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct StatsResponse {
    pub total_requests: i64,
    pub total_cost_usd: Option<f64>,
    pub unknown_cost_requests: i64,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub error_rate: f64,
    pub cache_hit_rate: f64,
}

/// `GET /v1/stats` — returns usage stats scoped strictly to the requesting API key hash.
pub async fn get_stats(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthContext>,
) -> Result<Json<StatsResponse>, ApiError> {
    let stats = state
        .usage_logger
        .stats_for_key(&auth.api_key_hash)
        .await
        .map_err(|err| {
            ApiError::provider_error(
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                err,
                &auth.request_id,
            )
        })?;

    Ok(Json(stats))
}
