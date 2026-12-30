use std::time::Duration;

use async_trait::async_trait;
use futures::stream;

use super::{
    Provider, ProviderError, ProviderRequest, ProviderResponse, ProviderStream, ProviderStreamChunk,
};

/// Mock provider for tests and local demos without paid APIs.
/// Can simulate delay, HTTP 429, HTTP 500 (or any status), and disconnected streams.
#[derive(Debug, Clone)]
pub struct MockProvider {
    pub name: String,
    pub delay_ms: u64,
    pub simulate_status: u16,
    pub simulate_stream_drop: bool,
    pub default_response: String,
}

impl MockProvider {
    pub fn new(
        name: impl Into<String>,
        delay_ms: u64,
        simulate_status: u16,
        simulate_stream_drop: bool,
        default_response: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            delay_ms,
            simulate_status,
            simulate_stream_drop,
            default_response: default_response.into(),
        }
    }
}

#[async_trait]
impl Provider for MockProvider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn chat_completion(
        &self,
        req: ProviderRequest,
    ) -> Result<ProviderResponse, ProviderError> {
        if self.delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
        }

        if self.simulate_stream_drop {
            return Err(ProviderError::StreamDisconnected(
                "simulated stream disconnect".to_string(),
            ));
        }

        match self.simulate_status {
            200..=299 => {
                let prompt_tokens = req
                    .messages
                    .iter()
                    .map(|m| m.content.split_whitespace().count() as u32)
                    .sum::<u32>();
                let completion_tokens = self.default_response.split_whitespace().count() as u32;
                Ok(ProviderResponse {
                    content: self.default_response.clone(),
                    prompt_tokens: Some(prompt_tokens),
                    completion_tokens: Some(completion_tokens),
                    finish_reason: "stop".to_string(),
                })
            }
            429 => Err(ProviderError::RateLimited {
                message: "simulated 429 too many requests".to_string(),
                retry_after_secs: None,
            }),
            status => Err(ProviderError::UpstreamStatus {
                status,
                message: format!("simulated HTTP {status} from mock provider"),
            }),
        }
    }

    async fn chat_completion_stream(
        &self,
        req: ProviderRequest,
    ) -> Result<ProviderStream, ProviderError> {
        if self.delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
        }

        match self.simulate_status {
            200..=299 => {}
            429 => {
                return Err(ProviderError::RateLimited {
                    message: "simulated 429 too many requests".to_string(),
                    retry_after_secs: None,
                });
            }
            status => {
                return Err(ProviderError::UpstreamStatus {
                    status,
                    message: format!("simulated HTTP {status} from mock provider"),
                });
            }
        }

        let prompt_tokens = req
            .messages
            .iter()
            .map(|m| m.content.split_whitespace().count() as u32)
            .sum::<u32>();

        let words: Vec<String> = self
            .default_response
            .split_whitespace()
            .map(|w| w.to_string())
            .collect();
        let completion_tokens = words.len() as u32;
        let simulate_drop = self.simulate_stream_drop;

        let mut items: Vec<Result<ProviderStreamChunk, ProviderError>> = Vec::new();
        for (idx, word) in words.iter().enumerate() {
            let prefix = if idx == 0 { "" } else { " " };
            items.push(Ok(ProviderStreamChunk {
                delta: format!("{prefix}{word}"),
                finish_reason: None,
                prompt_tokens: None,
                completion_tokens: None,
            }));
            if simulate_drop && idx == 0 {
                items.push(Err(ProviderError::StreamDisconnected(
                    "simulated stream disconnect mid-stream".to_string(),
                )));
                return Ok(Box::pin(stream::iter(items)));
            }
        }

        items.push(Ok(ProviderStreamChunk {
            delta: String::new(),
            finish_reason: Some("stop".to_string()),
            prompt_tokens: Some(prompt_tokens),
            completion_tokens: Some(completion_tokens),
        }));

        Ok(Box::pin(stream::iter(items)))
    }
}
