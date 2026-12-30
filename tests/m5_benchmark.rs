use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::json;
use tokio::task::JoinSet;
use tower::ServiceExt;

use llm_gateway::cache::SemanticCache;
use llm_gateway::config::{
    AppConfig, CacheConfig, HashedApiKey, ModelConfig, ProviderConfig, RateLimitConfig,
    RetryConfig, ServerConfig,
};
use llm_gateway::middleware::rate_limit::RateLimiter;
use llm_gateway::usage::UsageLogger;
use llm_gateway::{AppState, build_providers, build_router};

const BENCH_KEY: &str = "bench-key-with-at-least-32-bytes-length-999";

#[tokio::test]
async fn benchmark_100_concurrent_requests_mock_provider() {
    let mut providers = HashMap::new();
    providers.insert(
        "mock".to_string(),
        ProviderConfig::Mock {
            delay_ms: 0,
            simulate_status: 200,
            simulate_stream_drop: false,
            default_response: "ok".to_string(),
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
        rate_limit: RateLimitConfig {
            requests_per_minute: 1000,
        },
        retry: RetryConfig::default(),
        cache: CacheConfig::default(),
        providers,
        models,
    };

    let built_providers = build_providers(&config).expect("mock provider should build");
    let state = AppState {
        config: Arc::new(config),
        providers: Arc::new(built_providers),
        api_keys: Arc::new(vec![HashedApiKey::from_raw(BENCH_KEY)]),
        usage_logger: UsageLogger::noop(),
        rate_limiter: RateLimiter::new(1000),
        cache: SemanticCache::disabled(),
    };

    let app = build_router(state);
    let payload = json!({
        "model": "fast",
        "stream": false,
        "messages": [{"role": "user", "content": "Halo"}]
    })
    .to_string();

    let mut set = JoinSet::new();
    for _ in 0..100 {
        let app_c = app.clone();
        let body = payload.clone();
        set.spawn(async move {
            let start = Instant::now();
            let resp = app_c
                .oneshot(
                    Request::post("/v1/chat/completions")
                        .header("authorization", format!("Bearer {BENCH_KEY}"))
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            (resp.status(), ms)
        });
    }

    let mut latencies = Vec::with_capacity(100);
    while let Some(res) = set.join_next().await {
        let (status, ms) = res.unwrap();
        assert_eq!(status, StatusCode::OK);
        latencies.push(ms);
    }

    latencies.sort_by(|a, b| a.total_cmp(b));
    let p50 = latencies[49];
    let p95 = latencies[94];
    println!("BENCH_RESULT: n=100 errors=0 p50_ms={p50:.3} p95_ms={p95:.3}");
}
