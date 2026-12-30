use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};

use super::{
    ChatMessage, Provider, ProviderError, ProviderRequest, ProviderResponse, ProviderStream,
    ProviderStreamChunk,
};

/// Adapter for Google Gemini REST API (`generateContent` and `streamGenerateContent?alt=sse`).
#[derive(Debug, Clone)]
pub struct GeminiProvider {
    name: String,
    base_url: String,
    api_key: String,
    client: Client,
}

impl GeminiProvider {
    pub fn new(
        name: impl Into<String>,
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        timeout_ms: u64,
    ) -> Result<Self, ProviderError> {
        let client = Client::builder()
            .timeout(Duration::from_millis(timeout_ms))
            .build()
            .map_err(|e| ProviderError::Network(format!("failed to build HTTP client: {e}")))?;

        Ok(Self {
            name: name.into(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
            client,
        })
    }

    fn build_request_body(req: &ProviderRequest) -> GeminiRequest {
        let mut system_parts = Vec::new();
        let mut contents = Vec::new();

        for msg in &req.messages {
            if msg.role == "system" {
                system_parts.push(GeminiPart {
                    text: msg.content.clone(),
                });
            } else {
                let role = if msg.role == "assistant" {
                    "model"
                } else {
                    "user"
                };
                contents.push(GeminiContent {
                    role: role.to_string(),
                    parts: vec![GeminiPart {
                        text: msg.content.clone(),
                    }],
                });
            }
        }

        let system_instruction = if system_parts.is_empty() {
            None
        } else {
            Some(GeminiSystemInstruction {
                parts: system_parts,
            })
        };

        let generation_config = if req.temperature.is_some() || req.max_tokens.is_some() {
            Some(GeminiGenerationConfig {
                temperature: req.temperature,
                max_output_tokens: req.max_tokens,
            })
        } else {
            None
        };

        GeminiRequest {
            contents,
            system_instruction,
            generation_config,
        }
    }

    fn parse_chunk(parsed: GeminiResponse) -> ProviderStreamChunk {
        let delta = parsed
            .candidates
            .first()
            .and_then(|c| c.content.as_ref())
            .map(|c| {
                c.parts
                    .iter()
                    .map(|p| p.text.as_str())
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default();

        let finish_reason = parsed
            .candidates
            .first()
            .and_then(|c| c.finish_reason.clone())
            .map(|r| r.to_lowercase());

        let (prompt_tokens, completion_tokens) = match parsed.usage_metadata {
            Some(meta) => (meta.prompt_token_count, meta.candidates_token_count),
            None => (None, None),
        };

        ProviderStreamChunk {
            delta,
            finish_reason,
            prompt_tokens,
            completion_tokens,
        }
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiRequest {
    contents: Vec<GeminiContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_instruction: Option<GeminiSystemInstruction>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generation_config: Option<GeminiGenerationConfig>,
}

#[derive(Debug, Serialize)]
struct GeminiSystemInstruction {
    parts: Vec<GeminiPart>,
}

#[derive(Debug, Serialize, Deserialize)]
struct GeminiContent {
    #[serde(default)]
    role: String,
    #[serde(default)]
    parts: Vec<GeminiPart>,
}

#[derive(Debug, Serialize, Deserialize)]
struct GeminiPart {
    #[serde(default)]
    text: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiGenerationConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiResponse {
    #[serde(default)]
    candidates: Vec<GeminiCandidate>,
    #[serde(default)]
    usage_metadata: Option<GeminiUsageMetadata>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiCandidate {
    #[serde(default)]
    content: Option<GeminiContent>,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiUsageMetadata {
    #[serde(default)]
    prompt_token_count: Option<u32>,
    #[serde(default)]
    candidates_token_count: Option<u32>,
}

#[async_trait]
impl Provider for GeminiProvider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn chat_completion(
        &self,
        req: ProviderRequest,
    ) -> Result<ProviderResponse, ProviderError> {
        let url = format!(
            "{}/v1beta/models/{}:generateContent",
            self.base_url, req.upstream_model
        );
        let body = Self::build_request_body(&req);

        let response = self
            .client
            .post(&url)
            .header("x-goog-api-key", &self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e| {
                if e.is_timeout() {
                    ProviderError::Timeout(format!("Gemini request timed out: {e}"))
                } else {
                    ProviderError::Network(format!("Gemini request failed: {e}"))
                }
            })?;

        let status = response.status();
        if status.as_u16() == 429 {
            return Err(ProviderError::RateLimited {
                message: "Gemini returned 429".to_string(),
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

        let parsed: GeminiResponse = response.json().await.map_err(|e| {
            ProviderError::InvalidResponse(format!("failed to parse Gemini JSON: {e}"))
        })?;

        let chunk = Self::parse_chunk(parsed);
        Ok(ProviderResponse {
            content: chunk.delta,
            prompt_tokens: chunk.prompt_tokens,
            completion_tokens: chunk.completion_tokens,
            finish_reason: chunk.finish_reason.unwrap_or_else(|| "stop".to_string()),
        })
    }

    async fn chat_completion_stream(
        &self,
        req: ProviderRequest,
    ) -> Result<ProviderStream, ProviderError> {
        let url = format!(
            "{}/v1beta/models/{}:streamGenerateContent?alt=sse",
            self.base_url, req.upstream_model
        );
        let body = Self::build_request_body(&req);

        let response = self
            .client
            .post(&url)
            .header("x-goog-api-key", &self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e| {
                if e.is_timeout() {
                    ProviderError::Timeout(format!("Gemini stream timed out: {e}"))
                } else {
                    ProviderError::Network(format!("Gemini stream failed: {e}"))
                }
            })?;

        let status = response.status();
        if status.as_u16() == 429 {
            return Err(ProviderError::RateLimited {
                message: "Gemini returned 429".to_string(),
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

        let byte_stream = response.bytes_stream();
        // Dropping this stream drops `byte_stream`, cancelling the upstream HTTP request.
        let s = futures::stream::unfold(
            (byte_stream, String::new()),
            |(mut bs, mut buf)| async move {
                loop {
                    if let Some(pos) = buf.find('\n') {
                        let line = buf[..pos].trim().to_string();
                        buf.drain(..=pos);
                        if let Some(json_str) = line.strip_prefix("data:") {
                            let json_str = json_str.trim();
                            if json_str.is_empty() || json_str == "[DONE]" {
                                continue;
                            }
                            match serde_json::from_str::<GeminiResponse>(json_str) {
                                Ok(parsed) => {
                                    return Some((Ok(Self::parse_chunk(parsed)), (bs, buf)));
                                }
                                Err(e) => {
                                    return Some((
                                        Err(ProviderError::InvalidResponse(format!(
                                            "invalid Gemini SSE chunk: {e}"
                                        ))),
                                        (bs, buf),
                                    ));
                                }
                            }
                        }
                        continue;
                    }

                    match bs.next().await {
                        Some(Ok(bytes)) => {
                            buf.push_str(&String::from_utf8_lossy(&bytes));
                        }
                        Some(Err(e)) => {
                            return Some((
                                Err(ProviderError::StreamDisconnected(format!(
                                    "Gemini stream error: {e}"
                                ))),
                                (bs, buf),
                            ));
                        }
                        None => return None,
                    }
                }
            },
        );

        Ok(Box::pin(s))
    }
}

/// Helper to keep unused import clean in case ChatMessage is used in future tests.
#[allow(dead_code)]
fn _check_msg(_: &ChatMessage) {}
