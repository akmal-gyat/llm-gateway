use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::header::AUTHORIZATION;
use axum::middleware::Next;
use axum::response::Response;
use subtle::ConstantTimeEq;
use uuid::Uuid;

use crate::config::HashedApiKey;
use crate::error::ApiError;

/// Authenticated caller context injected into request extensions.
#[derive(Debug, Clone)]
pub struct AuthContext {
    pub api_key_hash: String,
    pub request_id: String,
}

/// Validates `Authorization: Bearer <key>` against SHA-256 hashes using constant-time equality.
pub async fn require_bearer_auth(
    State(api_keys): State<Arc<Vec<HashedApiKey>>>,
    mut req: Request,
    next: Next,
) -> Result<Response, ApiError> {
    let request_id = Uuid::new_v4().to_string();

    let header_value = req
        .headers()
        .get(AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| ApiError::unauthorized("Missing Authorization header", &request_id))?;

    let token = header_value
        .strip_prefix("Bearer ")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ApiError::unauthorized("Authorization header must use Bearer scheme", &request_id)
        })?;

    let candidate = HashedApiKey::from_raw(token);

    // Check every key in constant time without short-circuiting.
    let mut matched_hash: Option<String> = None;
    for stored in api_keys.iter() {
        if bool::from(candidate.digest.ct_eq(&stored.digest)) {
            matched_hash = Some(stored.hex.clone());
        }
    }

    let api_key_hash =
        matched_hash.ok_or_else(|| ApiError::unauthorized("Invalid API key", &request_id))?;

    req.extensions_mut().insert(AuthContext {
        api_key_hash,
        request_id,
    });

    Ok(next.run(req).await)
}
