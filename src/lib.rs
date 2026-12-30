pub mod cache;
pub mod config;
pub mod error;
pub mod middleware;
pub mod providers;
pub mod routes;
pub mod usage;

use std::collections::HashMap;
use std::env;
use std::sync::Arc;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::middleware::from_fn_with_state;
use axum::routing::{get, post};

use cache::SemanticCache;
use config::{AppConfig, HashedApiKey, ProviderConfig};
use middleware::rate_limit::RateLimiter;
use providers::gemini::GeminiProvider;
use providers::mock::MockProvider;
use providers::ollama::OllamaProvider;
use providers::{Provider, ProviderError};
use usage::UsageLogger;

/// Shared application state passed to Axum handlers.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<AppConfig>,
    pub providers: Arc<HashMap<String, Arc<dyn Provider>>>,
    pub api_keys: Arc<Vec<HashedApiKey>>,
    pub usage_logger: UsageLogger,
    pub rate_limiter: RateLimiter,
    pub cache: SemanticCache,
}

/// Builds provider adapter instances from configuration.
pub fn build_providers(
    config: &AppConfig,
) -> Result<HashMap<String, Arc<dyn Provider>>, ProviderError> {
    let mut map: HashMap<String, Arc<dyn Provider>> = HashMap::new();
    for (name, pcfg) in &config.providers {
        let adapter: Arc<dyn Provider> = match pcfg {
            ProviderConfig::Mock {
                delay_ms,
                simulate_status,
                simulate_stream_drop,
                default_response,
            } => Arc::new(MockProvider::new(
                name.clone(),
                *delay_ms,
                *simulate_status,
                *simulate_stream_drop,
                default_response.clone(),
            )),
            ProviderConfig::Ollama {
                base_url,
                timeout_ms,
            } => {
                let timeout = timeout_ms.unwrap_or(config.server.default_timeout_ms);
                Arc::new(OllamaProvider::new(
                    name.clone(),
                    base_url.clone(),
                    timeout,
                )?)
            }
            ProviderConfig::Gemini {
                base_url,
                api_key_env,
                timeout_ms,
            } => {
                let timeout = timeout_ms.unwrap_or(config.server.default_timeout_ms);
                let api_key = env::var(api_key_env).map_err(|_| {
                    ProviderError::InvalidResponse(format!(
                        "missing environment variable '{api_key_env}' for Gemini provider '{name}'"
                    ))
                })?;
                if api_key.trim().is_empty() {
                    return Err(ProviderError::InvalidResponse(format!(
                        "environment variable '{api_key_env}' for Gemini provider '{name}' is empty"
                    )));
                }
                Arc::new(GeminiProvider::new(
                    name.clone(),
                    base_url.clone(),
                    api_key,
                    timeout,
                )?)
            }
        };
        map.insert(name.clone(), adapter);
    }
    Ok(map)
}

/// Constructs the Axum router with public `/health` and authenticated `/v1/*` routes.
pub fn build_router(state: AppState) -> Router {
    let max_body = state.config.server.max_body_bytes;
    let protected = Router::new()
        .route("/v1/models", get(routes::models::list_models))
        .route("/v1/stats", get(routes::stats::get_stats))
        .route("/v1/chat/completions", post(routes::chat::chat_completions))
        .route_layer(from_fn_with_state(
            state.rate_limiter.clone(),
            middleware::rate_limit::enforce_rate_limit,
        ))
        .route_layer(from_fn_with_state(
            state.api_keys.clone(),
            middleware::auth::require_bearer_auth,
        ));

    Router::new()
        .route("/health", get(routes::health::health))
        .merge(protected)
        .layer(DefaultBodyLimit::max(max_body))
        .with_state(state)
}
