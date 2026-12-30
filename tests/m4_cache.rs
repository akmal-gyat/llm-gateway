use std::collections::HashMap;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::json;
use tower::ServiceExt;

use llm_gateway::cache::{
    InMemoryCacheStore, MockEmbeddingProvider, SemanticCache, collection_name_for,
};
use llm_gateway::config::{
    AppConfig, CacheConfig, HashedApiKey, ModelConfig, ProviderConfig, RateLimitConfig,
    RetryConfig, ServerConfig,
};
use llm_gateway::middleware::rate_limit::RateLimiter;
use llm_gateway::usage::UsageLogger;
use llm_gateway::{AppState, build_providers, build_router};

const KEY_A: &str = "cache-test-key-alpha-at-least-32-bytes-123";
const KEY_B: &str = "cache-test-key-bravo-at-least-32-bytes-456";

fn build_cache_app(cache: SemanticCache, default_response: &str) -> (axum::Router, UsageLogger) {
    let mut providers = HashMap::new();
    providers.insert(
        "mock".to_string(),
        ProviderConfig::Mock {
            delay_ms: 0,
            simulate_status: 200,
            simulate_stream_drop: false,
            default_response: default_response.to_string(),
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

    let logger = UsageLogger::in_memory();
    let built_providers = build_providers(&config).expect("mock provider should build");
    let state = AppState {
        config: Arc::new(config),
        providers: Arc::new(built_providers),
        api_keys: Arc::new(vec![
            HashedApiKey::from_raw(KEY_A),
            HashedApiKey::from_raw(KEY_B),
        ]),
        usage_logger: logger.clone(),
        rate_limiter: RateLimiter::new(60),
        cache,
    };

    (build_router(state), logger)
}

#[test]
fn collection_name_separates_model_and_dimension() {
    let c1 = collection_name_for("cache", "nomic-embed-text", 768);
    let c2 = collection_name_for("cache", "nomic-embed-text", 384);
    let c3 = collection_name_for("cache", "other-model", 768);
    assert_ne!(c1, c2);
    assert_ne!(c1, c3);
}

#[tokio::test]
async fn cache_hit_miss_bypass_and_key_isolation() {
    let embedder = Arc::new(MockEmbeddingProvider {
        dim: 64,
        fail: false,
    });
    let store = Arc::new(InMemoryCacheStore::default());
    let cache =
        SemanticCache::with_components(true, 0.95, 3600, "test_cache".to_string(), embedder, store);

    let (app, logger) = build_cache_app(cache, "cached answer");
    let payload = json!({
        "model": "fast",
        "messages": [{"role": "user", "content": "apa itu rust"}]
    });

    // 1. First call by key A -> miss
    let resp1 = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", format!("Bearer {KEY_A}"))
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp1.status(), StatusCode::OK);

    // 2. Second identical call by key A -> hit
    let resp2 = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", format!("Bearer {KEY_A}"))
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::OK);

    // 3. Call by key A with X-Cache: off -> bypass (miss)
    let resp3 = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", format!("Bearer {KEY_A}"))
                .header("x-cache", "off")
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp3.status(), StatusCode::OK);

    // 4. Call by key B with same prompt -> miss (cache isolated per API key)
    let resp4 = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", format!("Bearer {KEY_B}"))
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp4.status(), StatusCode::OK);

    let recs = logger.records().await;
    assert_eq!(recs.len(), 4);
    assert!(!recs[0].cache_hit);
    assert!(recs[1].cache_hit);
    assert!(!recs[2].cache_hit);
    assert!(!recs[3].cache_hit);
}

#[tokio::test]
async fn cache_is_fail_open_when_embedding_fails() {
    let embedder = Arc::new(MockEmbeddingProvider {
        dim: 64,
        fail: true,
    });
    let store = Arc::new(InMemoryCacheStore::default());
    let cache = SemanticCache::with_components(
        true,
        0.9,
        3600,
        "test_fail_open".to_string(),
        embedder,
        store,
    );

    let (app, logger) = build_cache_app(cache, "served despite cache failure");
    let resp = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", format!("Bearer {KEY_A}"))
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "fast",
                        "messages": [{"role": "user", "content": "Halo"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "served despite cache failure"
    );
    let recs = logger.records().await;
    assert!(!recs[0].cache_hit);
}
