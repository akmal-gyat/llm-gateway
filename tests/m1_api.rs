use std::collections::HashMap;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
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

fn test_app() -> axum::Router {
    let mut providers = HashMap::new();
    providers.insert(
        "mock".to_string(),
        ProviderConfig::Mock {
            delay_ms: 0,
            simulate_status: 200,
            simulate_stream_drop: false,
            default_response: "mock reply".to_string(),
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

async fn response_json(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn health_is_public() {
    let app = test_app();
    let resp = app
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = response_json(resp).await;
    assert_eq!(body["status"], "ok");
}

#[tokio::test]
async fn missing_bearer_key_returns_401() {
    let app = test_app();
    let resp = app
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    let body = response_json(resp).await;
    assert_eq!(body["error"]["type"], "authentication_error");
    assert!(body["error"]["request_id"].is_string());
}

#[tokio::test]
async fn list_models_returns_configured_aliases() {
    let app = test_app();
    let resp = app
        .oneshot(
            Request::get("/v1/models")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = response_json(resp).await;
    assert_eq!(body["data"][0]["id"], "fast");
}

#[tokio::test]
async fn chat_completion_success() {
    let app = test_app();
    let payload = json!({
        "model": "fast",
        "stream": false,
        "messages": [{"role": "user", "content": "Halo"}]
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
    let body = response_json(resp).await;
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], "fast");
    assert_eq!(body["choices"][0]["message"]["content"], "mock reply");
}

#[tokio::test]
async fn unknown_model_returns_404() {
    let app = test_app();
    let payload = json!({
        "model": "does-not-exist",
        "messages": [{"role": "user", "content": "Halo"}]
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
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let body = response_json(resp).await;
    assert_eq!(body["error"]["type"], "not_found_error");
}

#[tokio::test]
async fn invalid_role_returns_400() {
    let app = test_app();
    let payload = json!({
        "model": "fast",
        "messages": [{"role": "invalid", "content": "Halo"}]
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
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body = response_json(resp).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
}
