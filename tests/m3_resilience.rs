use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use futures::stream;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tokio::sync::Mutex;
use tower::ServiceExt;

use llm_gateway::cache::SemanticCache;
use llm_gateway::config::{
    AppConfig, CacheConfig, FallbackTarget, HashedApiKey, ModelConfig, ProviderConfig,
    RateLimitConfig, RetryConfig, ServerConfig,
};
use llm_gateway::middleware::rate_limit::RateLimiter;
use llm_gateway::providers::{
    Provider, ProviderError, ProviderRequest, ProviderResponse, ProviderStream, ProviderStreamChunk,
};
use llm_gateway::usage::UsageLogger;
use llm_gateway::{AppState, build_providers, build_router};

const TEST_KEY_A: &str = "test-key-alpha-at-least-32-bytes-length-123";
const TEST_KEY_B: &str = "test-key-bravo-at-least-32-bytes-length-456";

struct RecordingProvider {
    name: String,
    calls: Arc<AtomicUsize>,
    seen_models: Arc<Mutex<Vec<String>>>,
    mode: RecordingMode,
}

#[derive(Clone)]
enum RecordingMode {
    Ok(&'static str),
    Timeout,
    StreamDropMidway,
    StreamFailBeforeStart,
}

#[async_trait]
impl Provider for RecordingProvider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn chat_completion(
        &self,
        req: ProviderRequest,
    ) -> Result<ProviderResponse, ProviderError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen_models.lock().await.push(req.upstream_model);
        match self.mode {
            RecordingMode::Ok(text) => Ok(ProviderResponse {
                content: text.to_string(),
                prompt_tokens: Some(10),
                completion_tokens: Some(10),
                finish_reason: "stop".to_string(),
            }),
            RecordingMode::Timeout => Err(ProviderError::Timeout("simulated timeout".to_string())),
            RecordingMode::StreamDropMidway | RecordingMode::StreamFailBeforeStart => {
                Err(ProviderError::UpstreamStatus {
                    status: 500,
                    message: "not used".to_string(),
                })
            }
        }
    }

    async fn chat_completion_stream(
        &self,
        req: ProviderRequest,
    ) -> Result<ProviderStream, ProviderError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen_models.lock().await.push(req.upstream_model);
        match self.mode {
            RecordingMode::Ok(text) => Ok(Box::pin(stream::iter(vec![
                Ok(ProviderStreamChunk {
                    delta: text.to_string(),
                    finish_reason: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                }),
                Ok(ProviderStreamChunk {
                    delta: String::new(),
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: Some(10),
                    completion_tokens: Some(10),
                }),
            ]))),
            RecordingMode::StreamFailBeforeStart => Err(ProviderError::UpstreamStatus {
                status: 503,
                message: "unavailable before stream".to_string(),
            }),
            RecordingMode::StreamDropMidway => Ok(Box::pin(stream::iter(vec![
                Ok(ProviderStreamChunk {
                    delta: "partial".to_string(),
                    finish_reason: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                }),
                Err(ProviderError::StreamDisconnected(
                    "dropped midway".to_string(),
                )),
            ]))),
            RecordingMode::Timeout => Err(ProviderError::Timeout("simulated timeout".to_string())),
        }
    }
}

fn build_mock_app(
    primary_status: u16,
    fallbacks: Vec<FallbackTarget>,
    requests_per_minute: u32,
) -> (axum::Router, UsageLogger) {
    let mut providers = HashMap::new();
    providers.insert(
        "primary".to_string(),
        ProviderConfig::Mock {
            delay_ms: 0,
            simulate_status: primary_status,
            simulate_stream_drop: false,
            default_response: "from primary".to_string(),
        },
    );
    providers.insert(
        "backup".to_string(),
        ProviderConfig::Mock {
            delay_ms: 0,
            simulate_status: 200,
            simulate_stream_drop: false,
            default_response: "from backup".to_string(),
        },
    );

    let mut models = HashMap::new();
    models.insert(
        "fast".to_string(),
        ModelConfig {
            provider: "primary".to_string(),
            upstream_model: "primary-model".to_string(),
            fallbacks,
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
            requests_per_minute,
        },
        retry: RetryConfig {
            max_retries: 1,
            initial_backoff_ms: 1,
            total_request_timeout_ms: 5000,
        },
        cache: CacheConfig::default(),
        providers,
        models,
    };

    let logger = UsageLogger::in_memory();
    let built_providers = build_providers(&config).expect("mock providers should build");
    let state = AppState {
        config: Arc::new(config),
        providers: Arc::new(built_providers),
        api_keys: Arc::new(vec![
            HashedApiKey::from_raw(TEST_KEY_A),
            HashedApiKey::from_raw(TEST_KEY_B),
        ]),
        usage_logger: logger.clone(),
        rate_limiter: RateLimiter::new(requests_per_minute),
        cache: SemanticCache::disabled(),
    };

    (build_router(state), logger)
}

async fn response_json(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn fallback_triggers_on_429_and_uses_backup_model() {
    let (app, logger) = build_mock_app(
        429,
        vec![FallbackTarget {
            provider: "backup".to_string(),
            upstream_model: "backup-model-v2".to_string(),
            input_price_per_1m_usd: Some(1.0),
            output_price_per_1m_usd: Some(2.0),
        }],
        60,
    );
    let payload = json!({
        "model": "fast",
        "messages": [{"role": "user", "content": "Halo"}]
    });
    let resp = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY_A}"))
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = response_json(resp).await;
    assert_eq!(body["choices"][0]["message"]["content"], "from backup");

    let recs = logger.records().await;
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].provider, "backup");
    assert_eq!(recs[0].upstream_model, "backup-model-v2");
    assert!(recs[0].fallback_used);
}

#[tokio::test]
async fn fallback_triggers_on_500() {
    let (app, _logger) = build_mock_app(
        500,
        vec![FallbackTarget {
            provider: "backup".to_string(),
            upstream_model: "backup-model".to_string(),
            input_price_per_1m_usd: Some(0.0),
            output_price_per_1m_usd: Some(0.0),
        }],
        60,
    );
    let payload = json!({
        "model": "fast",
        "messages": [{"role": "user", "content": "Halo"}]
    });
    let resp = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY_A}"))
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn non_retryable_400_does_not_fallback() {
    let (app, _logger) = build_mock_app(
        400,
        vec![FallbackTarget {
            provider: "backup".to_string(),
            upstream_model: "backup-model".to_string(),
            input_price_per_1m_usd: Some(0.0),
            output_price_per_1m_usd: Some(0.0),
        }],
        60,
    );
    let payload = json!({
        "model": "fast",
        "messages": [{"role": "user", "content": "Halo"}]
    });
    let resp = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY_A}"))
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn rate_limit_returns_429_with_retry_after_header() {
    let (app, _logger) = build_mock_app(200, vec![], 1);
    let resp1 = app
        .clone()
        .oneshot(
            Request::get("/v1/models")
                .header("authorization", format!("Bearer {TEST_KEY_A}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp1.status(), StatusCode::OK);

    let resp2 = app
        .oneshot(
            Request::get("/v1/models")
                .header("authorization", format!("Bearer {TEST_KEY_A}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(resp2.headers().contains_key("retry-after"));
}

#[tokio::test]
async fn timeout_retries_max_retries_then_falls_back_with_backup_model() {
    let primary_calls = Arc::new(AtomicUsize::new(0));
    let primary_models = Arc::new(Mutex::new(Vec::new()));
    let backup_calls = Arc::new(AtomicUsize::new(0));
    let backup_models = Arc::new(Mutex::new(Vec::new()));

    let mut providers: HashMap<String, Arc<dyn Provider>> = HashMap::new();
    providers.insert(
        "primary".to_string(),
        Arc::new(RecordingProvider {
            name: "primary".to_string(),
            calls: primary_calls.clone(),
            seen_models: primary_models.clone(),
            mode: RecordingMode::Timeout,
        }),
    );
    providers.insert(
        "backup".to_string(),
        Arc::new(RecordingProvider {
            name: "backup".to_string(),
            calls: backup_calls.clone(),
            seen_models: backup_models.clone(),
            mode: RecordingMode::Ok("recovered from timeout"),
        }),
    );

    let mut models = HashMap::new();
    models.insert(
        "fast".to_string(),
        ModelConfig {
            provider: "primary".to_string(),
            upstream_model: "primary-model-a".to_string(),
            fallbacks: vec![FallbackTarget {
                provider: "backup".to_string(),
                upstream_model: "backup-model-b".to_string(),
                input_price_per_1m_usd: Some(0.0),
                output_price_per_1m_usd: Some(0.0),
            }],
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
        retry: RetryConfig {
            max_retries: 2,
            initial_backoff_ms: 1,
            total_request_timeout_ms: 5000,
        },
        cache: CacheConfig::default(),
        providers: HashMap::new(),
        models,
    };

    let state = AppState {
        config: Arc::new(config),
        providers: Arc::new(providers),
        api_keys: Arc::new(vec![HashedApiKey::from_raw(TEST_KEY_A)]),
        usage_logger: UsageLogger::in_memory(),
        rate_limiter: RateLimiter::new(60),
        cache: SemanticCache::disabled(),
    };

    let app = build_router(state);
    let payload = json!({
        "model": "fast",
        "messages": [{"role": "user", "content": "Halo"}]
    });
    let resp = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY_A}"))
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let body = response_json(resp).await;
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "recovered from timeout"
    );
    // 1 initial attempt + 2 retries = 3 calls to primary
    assert_eq!(primary_calls.load(Ordering::SeqCst), 3);
    assert_eq!(backup_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        backup_models.lock().await.as_slice(),
        &["backup-model-b".to_string()]
    );
}

#[tokio::test]
async fn streaming_fallback_before_first_chunk_but_not_mid_stream() {
    let backup_calls = Arc::new(AtomicUsize::new(0));
    let mut providers: HashMap<String, Arc<dyn Provider>> = HashMap::new();
    providers.insert(
        "fail_start".to_string(),
        Arc::new(RecordingProvider {
            name: "fail_start".to_string(),
            calls: Arc::new(AtomicUsize::new(0)),
            seen_models: Arc::new(Mutex::new(Vec::new())),
            mode: RecordingMode::StreamFailBeforeStart,
        }),
    );
    providers.insert(
        "drop_mid".to_string(),
        Arc::new(RecordingProvider {
            name: "drop_mid".to_string(),
            calls: Arc::new(AtomicUsize::new(0)),
            seen_models: Arc::new(Mutex::new(Vec::new())),
            mode: RecordingMode::StreamDropMidway,
        }),
    );
    providers.insert(
        "backup".to_string(),
        Arc::new(RecordingProvider {
            name: "backup".to_string(),
            calls: backup_calls.clone(),
            seen_models: Arc::new(Mutex::new(Vec::new())),
            mode: RecordingMode::Ok("from stream backup"),
        }),
    );

    let mut models = HashMap::new();
    models.insert(
        "m_fail_start".to_string(),
        ModelConfig {
            provider: "fail_start".to_string(),
            upstream_model: "p1".to_string(),
            fallbacks: vec![FallbackTarget {
                provider: "backup".to_string(),
                upstream_model: "b1".to_string(),
                input_price_per_1m_usd: Some(0.0),
                output_price_per_1m_usd: Some(0.0),
            }],
            input_price_per_1m_usd: Some(0.0),
            output_price_per_1m_usd: Some(0.0),
        },
    );
    models.insert(
        "m_drop_mid".to_string(),
        ModelConfig {
            provider: "drop_mid".to_string(),
            upstream_model: "p2".to_string(),
            fallbacks: vec![FallbackTarget {
                provider: "backup".to_string(),
                upstream_model: "b2".to_string(),
                input_price_per_1m_usd: Some(0.0),
                output_price_per_1m_usd: Some(0.0),
            }],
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
        retry: RetryConfig {
            max_retries: 0,
            initial_backoff_ms: 1,
            total_request_timeout_ms: 5000,
        },
        cache: CacheConfig::default(),
        providers: HashMap::new(),
        models,
    };

    let state = AppState {
        config: Arc::new(config),
        providers: Arc::new(providers),
        api_keys: Arc::new(vec![HashedApiKey::from_raw(TEST_KEY_A)]),
        usage_logger: UsageLogger::in_memory(),
        rate_limiter: RateLimiter::new(60),
        cache: SemanticCache::disabled(),
    };
    let app = build_router(state);

    // 1. Failure before first chunk -> falls back to backup.
    let resp1 = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY_A}"))
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "m_fail_start",
                        "stream": true,
                        "messages": [{"role": "user", "content": "Halo"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let body1 =
        String::from_utf8_lossy(&resp1.into_body().collect().await.unwrap().to_bytes()).to_string();
    assert!(body1.contains("from stream backup"));
    assert_eq!(backup_calls.load(Ordering::SeqCst), 1);

    // 2. Mid-stream disconnect -> does NOT fall back.
    let resp2 = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY_A}"))
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "m_drop_mid",
                        "stream": true,
                        "messages": [{"role": "user", "content": "Halo"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let body2 =
        String::from_utf8_lossy(&resp2.into_body().collect().await.unwrap().to_bytes()).to_string();
    assert!(body2.contains("provider_stream_error"));
    assert!(!body2.contains("from stream backup"));
    assert_eq!(backup_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn stats_are_isolated_per_api_key() {
    let (app, _logger) = build_mock_app(200, vec![], 60);
    // Key A makes 1 chat request
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY_A}"))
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

    // Key B checks stats -> must see 0 requests
    let stats_b = app
        .oneshot(
            Request::get("/v1/stats")
                .header("authorization", format!("Bearer {TEST_KEY_B}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(stats_b.status(), StatusCode::OK);
    let body_b = response_json(stats_b).await;
    assert_eq!(body_b["total_requests"], 0);
    assert!(body_b["total_cost_usd"].is_null());
}

#[tokio::test]
async fn total_request_timeout_stops_retries_and_returns_504() {
    let mut providers = HashMap::new();
    providers.insert(
        "slow".to_string(),
        ProviderConfig::Mock {
            delay_ms: 200,
            simulate_status: 200,
            simulate_stream_drop: false,
            default_response: "too slow".to_string(),
        },
    );

    let mut models = HashMap::new();
    models.insert(
        "fast".to_string(),
        ModelConfig {
            provider: "slow".to_string(),
            upstream_model: "slow-model".to_string(),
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
        retry: RetryConfig {
            max_retries: 3,
            initial_backoff_ms: 50,
            total_request_timeout_ms: 50,
        },
        cache: CacheConfig::default(),
        providers,
        models,
    };

    let built_providers = build_providers(&config).expect("mock provider should build");
    let state = AppState {
        config: Arc::new(config),
        providers: Arc::new(built_providers),
        api_keys: Arc::new(vec![HashedApiKey::from_raw(TEST_KEY_A)]),
        usage_logger: UsageLogger::in_memory(),
        rate_limiter: RateLimiter::new(60),
        cache: SemanticCache::disabled(),
    };

    let app = build_router(state);
    let resp = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY_A}"))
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

    assert_eq!(resp.status(), StatusCode::GATEWAY_TIMEOUT);
}
