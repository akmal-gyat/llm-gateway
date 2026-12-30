use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::extract::{Extension, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::AppState;
use crate::cache::build_cache_context;
use crate::error::ApiError;
use crate::middleware::auth::AuthContext;
use crate::providers::{ChatMessage, Provider, ProviderError, ProviderRequest};
use crate::usage::{UsageRecord, estimate_cost_usd};

const ALLOWED_ROLES: &[&str] = &["system", "user", "assistant"];

struct ResolvedTarget {
    provider: Arc<dyn Provider>,
    upstream_model: String,
    input_price_per_1m_usd: Option<f64>,
    output_price_per_1m_usd: Option<f64>,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: UsageStats,
}

#[derive(Debug, Serialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    pub finish_reason: String,
}

#[derive(Debug, Serialize)]
pub struct UsageStats {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Serialize)]
struct ChatCompletionChunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChunkChoice>,
}

#[derive(Debug, Serialize)]
struct ChatChunkChoice {
    index: u32,
    delta: ChatChunkDelta,
    finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
struct ChatChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
}

/// `POST /v1/chat/completions` — OpenAI-compatible chat completions (non-streaming and SSE streaming).
pub async fn chat_completions(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthContext>,
    headers: HeaderMap,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let request_id = auth.request_id.clone();
    let record_id = Uuid::parse_str(&request_id).unwrap_or_else(|_| Uuid::new_v4());
    let started = Instant::now();

    let Json(req) = payload
        .map_err(|err| ApiError::bad_request(format!("Invalid JSON body: {err}"), &request_id))?;

    validate_request(&req, &request_id)?;

    let model_cfg = state.config.models.get(&req.model).ok_or_else(|| {
        ApiError::not_found(format!("Unknown model alias '{}'", req.model), &request_id)
    })?;

    let mut targets = Vec::with_capacity(1 + model_cfg.fallbacks.len());
    let primary_provider = state.providers.get(&model_cfg.provider).ok_or_else(|| {
        ApiError::provider_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Provider '{}' is not initialized", model_cfg.provider),
            &request_id,
        )
    })?;
    targets.push(ResolvedTarget {
        provider: primary_provider.clone(),
        upstream_model: model_cfg.upstream_model.clone(),
        input_price_per_1m_usd: model_cfg.input_price_per_1m_usd,
        output_price_per_1m_usd: model_cfg.output_price_per_1m_usd,
    });

    for fb in &model_cfg.fallbacks {
        let fb_provider = state.providers.get(&fb.provider).ok_or_else(|| {
            ApiError::provider_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Fallback provider '{}' is not initialized", fb.provider),
                &request_id,
            )
        })?;
        targets.push(ResolvedTarget {
            provider: fb_provider.clone(),
            upstream_model: fb.upstream_model.clone(),
            input_price_per_1m_usd: fb.input_price_per_1m_usd,
            output_price_per_1m_usd: fb.output_price_per_1m_usd,
        });
    }

    let max_retries = state.config.retry.max_retries;
    let initial_backoff_ms = state.config.retry.initial_backoff_ms;
    let deadline = tokio::time::Instant::now()
        + Duration::from_millis(state.config.retry.total_request_timeout_ms);

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let cache_bypass = headers
        .get("x-cache")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("off"));

    let cache_ctx = if !req.stream && !cache_bypass && state.cache.is_enabled() {
        Some(build_cache_context(
            &auth.api_key_hash,
            &req.model,
            &req.messages,
            req.temperature,
            req.max_tokens,
        ))
    } else {
        None
    };

    if let Some((ref prompt, ref ctx)) = cache_ctx
        && let Some(hit) = state.cache.lookup(prompt, ctx).await
    {
        state
            .usage_logger
            .log(UsageRecord {
                id: record_id,
                api_key_hash: auth.api_key_hash.clone(),
                model_alias: req.model.clone(),
                provider: "cache".to_string(),
                upstream_model: model_cfg.upstream_model.clone(),
                prompt_tokens: Some(0),
                completion_tokens: Some(0),
                cost_usd: Some(0.0),
                latency_ms: started.elapsed().as_millis() as i64,
                ttft_ms: None,
                status: 200,
                error_type: None,
                cache_hit: true,
                fallback_used: false,
            })
            .await;

        return Ok(Json(ChatCompletionResponse {
            id: format!("chatcmpl-{request_id}"),
            object: "chat.completion",
            created,
            model: req.model,
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_string(),
                    content: hit.content,
                },
                finish_reason: hit.finish_reason,
            }],
            usage: UsageStats {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
            },
        })
        .into_response());
    }

    if req.stream {
        let mut last_err: Option<(ProviderError, String, String)> = None;
        let mut chosen_stream = None;

        for (idx, target) in targets.iter().enumerate() {
            let mut attempt = 0;
            loop {
                let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
                if remaining.is_zero() {
                    last_err = Some((
                        ProviderError::Timeout("total request timeout exceeded".to_string()),
                        target.provider.name().to_string(),
                        target.upstream_model.clone(),
                    ));
                    break;
                }

                let provider_req = ProviderRequest {
                    upstream_model: target.upstream_model.clone(),
                    messages: req.messages.clone(),
                    temperature: req.temperature,
                    max_tokens: req.max_tokens,
                };

                let call_res = tokio::time::timeout(
                    remaining,
                    target.provider.chat_completion_stream(provider_req),
                )
                .await;

                let err = match call_res {
                    Ok(Ok(s)) => {
                        chosen_stream = Some((s, target, idx > 0));
                        break;
                    }
                    Ok(Err(e)) => e,
                    Err(_) => ProviderError::Timeout("total request timeout exceeded".to_string()),
                };

                let retryable = is_retryable(&err);
                if retryable && attempt < max_retries {
                    let wait = compute_backoff(&err, initial_backoff_ms, attempt);
                    let remaining_after =
                        deadline.saturating_duration_since(tokio::time::Instant::now());
                    if wait < remaining_after {
                        tokio::time::sleep(wait).await;
                        attempt += 1;
                        continue;
                    }
                }
                last_err = Some((
                    err,
                    target.provider.name().to_string(),
                    target.upstream_model.clone(),
                ));
                break;
            }
            if chosen_stream.is_some() {
                break;
            }
            if let Some((ref err, _, _)) = last_err
                && !is_retryable(err)
            {
                break;
            }
        }

        let (stream, target, fallback_used) = match chosen_stream {
            Some(v) => v,
            None => {
                let (err, failed_provider, failed_model) = last_err.unwrap_or_else(|| {
                    (
                        ProviderError::Network("no provider available".to_string()),
                        model_cfg.provider.clone(),
                        model_cfg.upstream_model.clone(),
                    )
                });
                let api_err = map_provider_error(err, &request_id);
                state
                    .usage_logger
                    .log(UsageRecord {
                        id: record_id,
                        api_key_hash: auth.api_key_hash.clone(),
                        model_alias: req.model.clone(),
                        provider: failed_provider,
                        upstream_model: failed_model,
                        prompt_tokens: None,
                        completion_tokens: None,
                        cost_usd: None,
                        latency_ms: started.elapsed().as_millis() as i64,
                        ttft_ms: None,
                        status: i32::from(api_err.status.as_u16()),
                        error_type: Some(api_err.error_type.clone()),
                        cache_hit: false,
                        fallback_used: targets.len() > 1,
                    })
                    .await;
                return Err(api_err);
            }
        };

        struct SseState {
            upstream: crate::providers::ProviderStream,
            model_alias: String,
            upstream_model: String,
            provider_name: String,
            input_price: Option<f64>,
            output_price: Option<f64>,
            usage_logger: crate::usage::UsageLogger,
            api_key_hash: String,
            chunk_id: String,
            record_id: Uuid,
            started: Instant,
            created: u64,
            ttft_ms: Option<i64>,
            prompt_tokens: Option<u32>,
            completion_tokens: Option<u32>,
            sent_role: bool,
            finished: bool,
            fallback_used: bool,
        }

        let initial = SseState {
            upstream: stream,
            model_alias: req.model.clone(),
            upstream_model: target.upstream_model.clone(),
            provider_name: target.provider.name().to_string(),
            input_price: target.input_price_per_1m_usd,
            output_price: target.output_price_per_1m_usd,
            usage_logger: state.usage_logger.clone(),
            api_key_hash: auth.api_key_hash.clone(),
            chunk_id: format!("chatcmpl-{request_id}"),
            record_id,
            started,
            created,
            ttft_ms: None,
            prompt_tokens: None,
            completion_tokens: None,
            sent_role: false,
            finished: false,
            fallback_used,
        };

        let sse_stream = futures::stream::unfold(initial, |mut st| async move {
            if st.finished {
                return None;
            }
            match st.upstream.next().await {
                Some(Ok(chunk)) => {
                    if st.ttft_ms.is_none() && !chunk.delta.is_empty() {
                        st.ttft_ms = Some(st.started.elapsed().as_millis() as i64);
                    }
                    if chunk.prompt_tokens.is_some() {
                        st.prompt_tokens = chunk.prompt_tokens;
                    }
                    if chunk.completion_tokens.is_some() {
                        st.completion_tokens = chunk.completion_tokens;
                    }

                    let role = if !st.sent_role {
                        st.sent_role = true;
                        Some("assistant")
                    } else {
                        None
                    };
                    let content = if chunk.delta.is_empty() {
                        None
                    } else {
                        Some(chunk.delta)
                    };

                    let payload = ChatCompletionChunk {
                        id: st.chunk_id.clone(),
                        object: "chat.completion.chunk",
                        created: st.created,
                        model: st.model_alias.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatChunkDelta { role, content },
                            finish_reason: chunk.finish_reason,
                        }],
                    };
                    let json = serde_json::to_string(&payload).unwrap_or_default();
                    Some((Ok::<Event, Infallible>(Event::default().data(json)), st))
                }
                Some(Err(err)) => {
                    st.finished = true;
                    let cost_usd = estimate_cost_usd(
                        st.prompt_tokens,
                        st.completion_tokens,
                        st.input_price,
                        st.output_price,
                    );
                    st.usage_logger
                        .log(UsageRecord {
                            id: st.record_id,
                            api_key_hash: st.api_key_hash.clone(),
                            model_alias: st.model_alias.clone(),
                            provider: st.provider_name.clone(),
                            upstream_model: st.upstream_model.clone(),
                            prompt_tokens: st.prompt_tokens.map(|v| v as i32),
                            completion_tokens: st.completion_tokens.map(|v| v as i32),
                            cost_usd,
                            latency_ms: st.started.elapsed().as_millis() as i64,
                            ttft_ms: st.ttft_ms,
                            status: 502,
                            error_type: Some("provider_stream_error".to_string()),
                            cache_hit: false,
                            fallback_used: st.fallback_used,
                        })
                        .await;
                    let err_json = serde_json::json!({
                        "error": {
                            "type": "provider_stream_error",
                            "message": err.to_string(),
                            "request_id": st.record_id.to_string()
                        }
                    })
                    .to_string();
                    Some((Ok::<Event, Infallible>(Event::default().data(err_json)), st))
                }
                None => {
                    st.finished = true;
                    let cost_usd = estimate_cost_usd(
                        st.prompt_tokens,
                        st.completion_tokens,
                        st.input_price,
                        st.output_price,
                    );
                    st.usage_logger
                        .log(UsageRecord {
                            id: st.record_id,
                            api_key_hash: st.api_key_hash.clone(),
                            model_alias: st.model_alias.clone(),
                            provider: st.provider_name.clone(),
                            upstream_model: st.upstream_model.clone(),
                            prompt_tokens: st.prompt_tokens.map(|v| v as i32),
                            completion_tokens: st.completion_tokens.map(|v| v as i32),
                            cost_usd,
                            latency_ms: st.started.elapsed().as_millis() as i64,
                            ttft_ms: st.ttft_ms,
                            status: 200,
                            error_type: None,
                            cache_hit: false,
                            fallback_used: st.fallback_used,
                        })
                        .await;
                    Some((Ok::<Event, Infallible>(Event::default().data("[DONE]")), st))
                }
            }
        });

        let sse = Sse::new(sse_stream).keep_alive(KeepAlive::default());
        return Ok(sse.into_response());
    }

    let mut last_err: Option<(ProviderError, String, String)> = None;
    let mut chosen_res = None;

    for (idx, target) in targets.iter().enumerate() {
        let mut attempt = 0;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                last_err = Some((
                    ProviderError::Timeout("total request timeout exceeded".to_string()),
                    target.provider.name().to_string(),
                    target.upstream_model.clone(),
                ));
                break;
            }

            let provider_req = ProviderRequest {
                upstream_model: target.upstream_model.clone(),
                messages: req.messages.clone(),
                temperature: req.temperature,
                max_tokens: req.max_tokens,
            };

            let call_res =
                tokio::time::timeout(remaining, target.provider.chat_completion(provider_req))
                    .await;

            let err = match call_res {
                Ok(Ok(res)) => {
                    chosen_res = Some((res, target, idx > 0));
                    break;
                }
                Ok(Err(e)) => e,
                Err(_) => ProviderError::Timeout("total request timeout exceeded".to_string()),
            };

            let retryable = is_retryable(&err);
            if retryable && attempt < max_retries {
                let wait = compute_backoff(&err, initial_backoff_ms, attempt);
                let remaining_after =
                    deadline.saturating_duration_since(tokio::time::Instant::now());
                if wait < remaining_after {
                    tokio::time::sleep(wait).await;
                    attempt += 1;
                    continue;
                }
            }
            last_err = Some((
                err,
                target.provider.name().to_string(),
                target.upstream_model.clone(),
            ));
            break;
        }
        if chosen_res.is_some() {
            break;
        }
        if let Some((ref err, _, _)) = last_err
            && !is_retryable(err)
        {
            break;
        }
    }

    let (result, target, fallback_used) = match chosen_res {
        Some(v) => v,
        None => {
            let (err, failed_provider, failed_model) = last_err.unwrap_or_else(|| {
                (
                    ProviderError::Network("no provider available".to_string()),
                    model_cfg.provider.clone(),
                    model_cfg.upstream_model.clone(),
                )
            });
            let api_err = map_provider_error(err, &request_id);
            state
                .usage_logger
                .log(UsageRecord {
                    id: record_id,
                    api_key_hash: auth.api_key_hash,
                    model_alias: req.model,
                    provider: failed_provider,
                    upstream_model: failed_model,
                    prompt_tokens: None,
                    completion_tokens: None,
                    cost_usd: None,
                    latency_ms: started.elapsed().as_millis() as i64,
                    ttft_ms: None,
                    status: i32::from(api_err.status.as_u16()),
                    error_type: Some(api_err.error_type.clone()),
                    cache_hit: false,
                    fallback_used: targets.len() > 1,
                })
                .await;
            return Err(api_err);
        }
    };

    let prompt_tokens = result.prompt_tokens.unwrap_or(0);
    let completion_tokens = result.completion_tokens.unwrap_or(0);
    let cost_usd = estimate_cost_usd(
        result.prompt_tokens,
        result.completion_tokens,
        target.input_price_per_1m_usd,
        target.output_price_per_1m_usd,
    );

    state
        .usage_logger
        .log(UsageRecord {
            id: record_id,
            api_key_hash: auth.api_key_hash,
            model_alias: req.model.clone(),
            provider: target.provider.name().to_string(),
            upstream_model: target.upstream_model.clone(),
            prompt_tokens: result.prompt_tokens.map(|v| v as i32),
            completion_tokens: result.completion_tokens.map(|v| v as i32),
            cost_usd,
            latency_ms: started.elapsed().as_millis() as i64,
            ttft_ms: None,
            status: 200,
            error_type: None,
            cache_hit: false,
            fallback_used,
        })
        .await;

    if let Some((ref prompt, ref ctx)) = cache_ctx {
        state
            .cache
            .store(prompt, ctx, &result.content, &result.finish_reason)
            .await;
    }

    Ok(Json(ChatCompletionResponse {
        id: format!("chatcmpl-{request_id}"),
        object: "chat.completion",
        created,
        model: req.model,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".to_string(),
                content: result.content,
            },
            finish_reason: result.finish_reason,
        }],
        usage: UsageStats {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
        },
    })
    .into_response())
}

fn validate_request(req: &ChatCompletionRequest, request_id: &str) -> Result<(), ApiError> {
    if req.model.trim().is_empty() {
        return Err(ApiError::bad_request(
            "Field 'model' must not be empty",
            request_id,
        ));
    }
    if req.messages.is_empty() {
        return Err(ApiError::bad_request(
            "Field 'messages' must contain at least one message",
            request_id,
        ));
    }
    for (idx, msg) in req.messages.iter().enumerate() {
        if !ALLOWED_ROLES.contains(&msg.role.as_str()) {
            return Err(ApiError::bad_request(
                format!(
                    "Invalid role '{}' at messages[{idx}]; allowed roles: system, user, assistant",
                    msg.role
                ),
                request_id,
            ));
        }
        if msg.content.trim().is_empty() {
            return Err(ApiError::bad_request(
                format!("Field 'messages[{idx}].content' must not be empty"),
                request_id,
            ));
        }
    }
    Ok(())
}

fn is_retryable(err: &ProviderError) -> bool {
    match err {
        ProviderError::RateLimited { .. } | ProviderError::Timeout(_) => true,
        ProviderError::UpstreamStatus { status, .. } => *status >= 500 || *status == 429,
        ProviderError::Network(_)
        | ProviderError::InvalidResponse(_)
        | ProviderError::StreamDisconnected(_) => false,
    }
}

/// Respects `Retry-After` if provided by the upstream; otherwise uses exponential backoff + jitter.
fn compute_backoff(err: &ProviderError, initial_backoff_ms: u64, attempt: u32) -> Duration {
    if let ProviderError::RateLimited {
        retry_after_secs: Some(secs),
        ..
    } = err
    {
        return Duration::from_secs(*secs);
    }

    let base_ms = initial_backoff_ms.saturating_mul(1u64 << attempt.min(10));
    let jitter_max = (base_ms / 2).max(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    let jitter_ms = nanos % jitter_max;
    Duration::from_millis(base_ms.saturating_add(jitter_ms))
}

fn map_provider_error(err: ProviderError, request_id: &str) -> ApiError {
    match err {
        ProviderError::RateLimited {
            message,
            retry_after_secs,
        } => ApiError::rate_limited_with_retry_after(message, request_id, retry_after_secs),
        ProviderError::Timeout(msg) => ApiError::gateway_timeout(msg, request_id),
        ProviderError::UpstreamStatus { status, message } => {
            let code = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY);
            ApiError::provider_error(code, message, request_id)
        }
        ProviderError::Network(msg)
        | ProviderError::InvalidResponse(msg)
        | ProviderError::StreamDisconnected(msg) => {
            ApiError::provider_error(StatusCode::BAD_GATEWAY, msg, request_id)
        }
    }
}
