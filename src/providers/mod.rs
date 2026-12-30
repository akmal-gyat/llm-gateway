pub mod gemini;
pub mod mock;
pub mod ollama;

use std::pin::Pin;

use async_trait::async_trait;
use futures::Stream;
use serde::{Deserialize, Serialize};

/// A single chat message compatible with the OpenAI Chat Completions format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Normalized request passed from the router to a provider adapter.
#[derive(Debug, Clone)]
pub struct ProviderRequest {
    pub upstream_model: String,
    pub messages: Vec<ChatMessage>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
}

/// Normalized non-streaming response returned by a provider adapter.
#[derive(Debug, Clone)]
pub struct ProviderResponse {
    pub content: String,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub finish_reason: String,
}

/// A single incremental chunk emitted during streaming chat completion.
#[derive(Debug, Clone)]
pub struct ProviderStreamChunk {
    pub delta: String,
    pub finish_reason: Option<String>,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
}

pub type ProviderStream =
    Pin<Box<dyn Stream<Item = Result<ProviderStreamChunk, ProviderError>> + Send>>;

/// Errors returned by provider adapters.
#[derive(Debug, Clone)]
pub enum ProviderError {
    RateLimited {
        message: String,
        retry_after_secs: Option<u64>,
    },
    UpstreamStatus {
        status: u16,
        message: String,
    },
    Timeout(String),
    Network(String),
    InvalidResponse(String),
    StreamDisconnected(String),
}

/// Parses a numeric `Retry-After` HTTP header value in seconds.
pub fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
}

impl std::fmt::Display for ProviderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProviderError::RateLimited { message, .. } => {
                write!(f, "provider rate limited: {message}")
            }
            ProviderError::UpstreamStatus { status, message } => {
                write!(f, "provider returned HTTP {status}: {message}")
            }
            ProviderError::Timeout(msg) => write!(f, "provider timeout: {msg}"),
            ProviderError::Network(msg) => write!(f, "provider network error: {msg}"),
            ProviderError::InvalidResponse(msg) => write!(f, "invalid provider response: {msg}"),
            ProviderError::StreamDisconnected(msg) => {
                write!(f, "provider stream disconnected: {msg}")
            }
        }
    }
}

impl std::error::Error for ProviderError {}

/// Trait implemented by every LLM provider adapter (mock, Ollama, Gemini, and later OpenAI).
#[async_trait]
pub trait Provider: Send + Sync {
    fn name(&self) -> &str;

    async fn chat_completion(
        &self,
        req: ProviderRequest,
    ) -> Result<ProviderResponse, ProviderError>;

    async fn chat_completion_stream(
        &self,
        req: ProviderRequest,
    ) -> Result<ProviderStream, ProviderError>;
}
