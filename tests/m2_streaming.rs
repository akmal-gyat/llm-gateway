use std::collections::HashMap;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::json;
use tower::ServiceExt;

use llm_gateway::cache::SemanticCache;
use llm_gateway::config::{
    AppConfig, CacheConfig, HashedApiKey, ModelConfig, ProviderConfig, RateLimitConfig,
    RetryConfig, ServerConfig,
};
use llm_gateway::middleware::rate_limit::RateLimiter;
use llm_gateway::usage::UsageLogger;
use llm_gateway::{AppState, build_providers, build_router};

const TEST_KEY: &str = "test-key-with-at-least-32-bytes-length-1234";

fn stream_test_app(simulate_stream_drop: bool) -> axum::Router {
    let mut providers = HashMap::new();
    providers.insert(
        "mock".to_string(),
        ProviderConfig::Mock {
            delay_ms: 0,
            simulate_status: 200,
            simulate_stream_drop,
            default_response: "Halo dunia streaming".to_string(),
        },
    );

    let mut models = HashMap::new();
    models.insert(
        "fast".to_string(),
        ModelConfig {
            provider: "mock".to_string(),
            upstream_model: "mock-fast".to_string(),
            fallbacks: vec![],
            input_price_per_1m_usd: Some(0.0),
            output_price_per_1m_usd: Some(0.0),
        },
    );

    let config = AppConfig {
        server: ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            max_body_bytes: 1024 * 1024,
            default_timeout_ms: 5000,
        },
        rate_limit: RateLimitConfig::default(),
        retry: RetryConfig::default(),
        cache: CacheConfig::default(),
        providers,
        models,
    };

    let built_providers = build_providers(&config).expect("mock provider should build");
    let state = AppState {
        config: Arc::new(config),
        providers: Arc::new(built_providers),
        api_keys: Arc::new(vec![HashedApiKey::from_raw(TEST_KEY)]),
        usage_logger: UsageLogger::noop(),
        rate_limiter: RateLimiter::new(60),
        cache: SemanticCache::disabled(),
    };

    build_router(state)
}

#[tokio::test]
async fn streaming_sse_returns_chunks_and_done() {
    let app = stream_test_app(false);
    let payload = json!({
        "model": "fast",
        "stream": true,
        "messages": [{"role": "user", "content": "Tes streaming"}]
    });
    let resp = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(content_type.starts_with("text/event-stream"));

    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body = String::from_utf8_lossy(&bytes);
    assert!(body.contains("chat.completion.chunk"));
    assert!(body.contains("Halo"));
    assert!(body.contains("data: [DONE]"));
}

#[tokio::test]
async fn streaming_sse_handles_mid_stream_disconnect() {
    let app = stream_test_app(true);
    let payload = json!({
        "model": "fast",
        "stream": true,
        "messages": [{"role": "user", "content": "Tes putus"}]
    });
    let resp = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body = String::from_utf8_lossy(&bytes);
    assert!(body.contains("provider_stream_error"));
    assert!(!body.contains("data: [DONE]"));
}
