use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};

use super::{
    ChatMessage, Provider, ProviderError, ProviderRequest, ProviderResponse, ProviderStream,
    ProviderStreamChunk,
};

/// Adapter for Ollama's official `POST /api/chat` endpoint.
#[derive(Debug, Clone)]
pub struct OllamaProvider {
    name: String,
    base_url: String,
    client: Client,
}

impl OllamaProvider {
    pub fn new(
        name: impl Into<String>,
        base_url: impl Into<String>,
        timeout_ms: u64,
    ) -> Result<Self, ProviderError> {
        let client = Client::builder()
            .timeout(Duration::from_millis(timeout_ms))
            .build()
            .map_err(|e| ProviderError::Network(format!("failed to build HTTP client: {e}")))?;

        Ok(Self {
            name: name.into(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            client,
        })
    }
}

#[derive(Debug, Serialize)]
struct OllamaChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    options: Option<OllamaOptions>,
}

#[derive(Debug, Serialize)]
struct OllamaOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_predict: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct OllamaChatResponse {
    message: OllamaMessage,
    #[serde(default)]
    done: bool,
    #[serde(default)]
    done_reason: Option<String>,
    #[serde(default)]
    prompt_eval_count: Option<u32>,
    #[serde(default)]
    eval_count: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct OllamaMessage {
    content: String,
}

#[async_trait]
impl Provider for OllamaProvider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn chat_completion(
        &self,
        req: ProviderRequest,
    ) -> Result<ProviderResponse, ProviderError> {
        let url = format!("{}/api/chat", self.base_url);
        let options = if req.temperature.is_some() || req.max_tokens.is_some() {
            Some(OllamaOptions {
                temperature: req.temperature,
                num_predict: req.max_tokens,
            })
        } else {
            None
        };

        let body = OllamaChatRequest {
            model: &req.upstream_model,
            messages: &req.messages,
            stream: false,
            options,
        };

        let response = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| {
                if e.is_timeout() {
                    ProviderError::Timeout(format!("Ollama request timed out: {e}"))
                } else {
                    ProviderError::Network(format!("Ollama request failed: {e}"))
                }
            })?;

        let status = response.status();
        if status.as_u16() == 429 {
            return Err(ProviderError::RateLimited {
                message: "Ollama returned 429".to_string(),
                retry_after_secs: super::parse_retry_after(response.headers()),
            });
        }
        if !status.is_success() {
            let text = response
                .text()
                .await
                .unwrap_or_else(|_| "unable to read error body".to_string());
            return Err(ProviderError::UpstreamStatus {
                status: status.as_u16(),
                message: text,
            });
        }

        let parsed: OllamaChatResponse = response.json().await.map_err(|e| {
            ProviderError::InvalidResponse(format!("failed to parse Ollama JSON: {e}"))
        })?;

        Ok(ProviderResponse {
            content: parsed.message.content,
            prompt_tokens: parsed.prompt_eval_count,
            completion_tokens: parsed.eval_count,
            finish_reason: parsed.done_reason.unwrap_or_else(|| "stop".to_string()),
        })
    }

    async fn chat_completion_stream(
        &self,
        req: ProviderRequest,
    ) -> Result<ProviderStream, ProviderError> {
        let url = format!("{}/api/chat", self.base_url);
        let options = if req.temperature.is_some() || req.max_tokens.is_some() {
            Some(OllamaOptions {
                temperature: req.temperature,
                num_predict: req.max_tokens,
            })
        } else {
            None
        };

        let body = OllamaChatRequest {
            model: &req.upstream_model,
            messages: &req.messages,
            stream: true,
            options,
        };

        let response = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| {
                if e.is_timeout() {
                    ProviderError::Timeout(format!("Ollama stream timed out: {e}"))
                } else {
                    ProviderError::Network(format!("Ollama stream failed: {e}"))
                }
            })?;

        let status = response.status();
        if status.as_u16() == 429 {
            return Err(ProviderError::RateLimited {
                message: "Ollama returned 429".to_string(),
                retry_after_secs: super::parse_retry_after(response.headers()),
            });
        }
        if !status.is_success() {
            let text = response
                .text()
                .await
                .unwrap_or_else(|_| "unable to read error body".to_string());
            return Err(ProviderError::UpstreamStatus {
                status: status.as_u16(),
                message: text,
            });
        }

        let mut byte_stream = response.bytes_stream();
        let output = async_stream_ndjson(&mut byte_stream);
        let _ = output;

        // Dropping this stream drops `response.bytes_stream()`, cancelling the upstream request.
        let s = futures::stream::unfold(
            (byte_stream, String::new()),
            |(mut bs, mut buf)| async move {
                loop {
                    if let Some(pos) = buf.find('\n') {
                        let line = buf[..pos].trim().to_string();
                        buf.drain(..=pos);
                        if line.is_empty() {
                            continue;
                        }
                        match serde_json::from_str::<OllamaChatResponse>(&line) {
                            Ok(parsed) => {
                                let chunk = ProviderStreamChunk {
                                    delta: parsed.message.content,
                                    finish_reason: if parsed.done {
                                        Some(
                                            parsed
                                                .done_reason
                                                .unwrap_or_else(|| "stop".to_string()),
                                        )
                                    } else {
                                        None
                                    },
                                    prompt_tokens: parsed.prompt_eval_count,
                                    completion_tokens: parsed.eval_count,
                                };
                                return Some((Ok(chunk), (bs, buf)));
                            }
                            Err(e) => {
                                return Some((
                                    Err(ProviderError::InvalidResponse(format!(
                                        "invalid Ollama stream line: {e}"
                                    ))),
                                    (bs, buf),
                                ));
                            }
                        }
                    }

                    match bs.next().await {
                        Some(Ok(bytes)) => {
                            buf.push_str(&String::from_utf8_lossy(&bytes));
                        }
                        Some(Err(e)) => {
                            return Some((
                                Err(ProviderError::StreamDisconnected(format!(
                                    "Ollama stream error: {e}"
                                ))),
                                (bs, buf),
                            ));
                        }
                        None => {
                            let remaining = buf.trim().to_string();
                            buf.clear();
                            if remaining.is_empty() {
                                return None;
                            }
                            match serde_json::from_str::<OllamaChatResponse>(&remaining) {
                                Ok(parsed) => {
                                    let chunk = ProviderStreamChunk {
                                        delta: parsed.message.content,
                                        finish_reason: if parsed.done {
                                            Some(
                                                parsed
                                                    .done_reason
                                                    .unwrap_or_else(|| "stop".to_string()),
                                            )
                                        } else {
                                            None
                                        },
                                        prompt_tokens: parsed.prompt_eval_count,
                                        completion_tokens: parsed.eval_count,
                                    };
                                    return Some((Ok(chunk), (bs, buf)));
                                }
                                Err(e) => {
                                    return Some((
                                        Err(ProviderError::InvalidResponse(format!(
                                            "invalid trailing Ollama stream line: {e}"
                                        ))),
                                        (bs, buf),
                                    ));
                                }
                            }
                        }
                    }
                }
            },
        );

        Ok(Box::pin(s))
    }
}

fn async_stream_ndjson<T>(_: &mut T) {}
