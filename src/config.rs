use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;
use sha2::{Digest, Sha256};

/// Minimum length in bytes for each gateway API key (per docs/DECISIONS.md).
pub const MIN_API_KEY_BYTES: usize = 32;

/// Default maximum request body size: 1 MB (per PRD NFR).
pub const DEFAULT_MAX_BODY_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, Deserialize)]
pub struct AppConfig {
    pub server: ServerConfig,
    #[serde(default)]
    pub rate_limit: RateLimitConfig,
    #[serde(default)]
    pub retry: RetryConfig,
    #[serde(default)]
    pub cache: CacheConfig,
    pub providers: HashMap<String, ProviderConfig>,
    pub models: HashMap<String, ModelConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CacheConfig {
    /// Disabled by default until similarity threshold is evaluated (per docs/DECISIONS.md).
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_qdrant_url")]
    pub qdrant_url: String,
    #[serde(default = "default_collection_prefix")]
    pub collection_prefix: String,
    #[serde(default = "default_embedding_provider")]
    pub embedding_provider: String,
    #[serde(default = "default_embedding_model")]
    pub embedding_model: String,
    #[serde(default = "default_embedding_dim")]
    pub embedding_dim: usize,
    #[serde(default = "default_ollama_embed_url")]
    pub embedding_base_url: String,
    #[serde(default = "default_similarity_threshold")]
    pub similarity_threshold: f32,
    #[serde(default = "default_cache_ttl_secs")]
    pub ttl_secs: u64,
    #[serde(default = "default_cache_timeout_ms")]
    pub timeout_ms: u64,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            qdrant_url: default_qdrant_url(),
            collection_prefix: default_collection_prefix(),
            embedding_provider: default_embedding_provider(),
            embedding_model: default_embedding_model(),
            embedding_dim: default_embedding_dim(),
            embedding_base_url: default_ollama_embed_url(),
            similarity_threshold: default_similarity_threshold(),
            ttl_secs: default_cache_ttl_secs(),
            timeout_ms: default_cache_timeout_ms(),
        }
    }
}

fn default_qdrant_url() -> String {
    "http://127.0.0.1:6333".to_string()
}

fn default_collection_prefix() -> String {
    "llm_gateway_cache".to_string()
}

fn default_embedding_provider() -> String {
    "mock".to_string()
}

fn default_embedding_model() -> String {
    "mock-embed-v1".to_string()
}

fn default_embedding_dim() -> usize {
    64
}

fn default_ollama_embed_url() -> String {
    "http://127.0.0.1:11434".to_string()
}

fn default_similarity_threshold() -> f32 {
    0.92
}

fn default_cache_ttl_secs() -> u64 {
    3600
}

fn default_cache_timeout_ms() -> u64 {
    2000
}

#[derive(Debug, Clone, Deserialize)]
pub struct RateLimitConfig {
    #[serde(default = "default_requests_per_minute")]
    pub requests_per_minute: u32,
}

impl Default for RateLimitConfig {
    fn default() -> Self {
        Self {
            requests_per_minute: default_requests_per_minute(),
        }
    }
}

fn default_requests_per_minute() -> u32 {
    60
}

#[derive(Debug, Clone, Deserialize)]
pub struct RetryConfig {
    #[serde(default = "default_max_retries")]
    pub max_retries: u32,
    #[serde(default = "default_initial_backoff_ms")]
    pub initial_backoff_ms: u64,
    #[serde(default = "default_total_request_timeout_ms")]
    pub total_request_timeout_ms: u64,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: default_max_retries(),
            initial_backoff_ms: default_initial_backoff_ms(),
            total_request_timeout_ms: default_total_request_timeout_ms(),
        }
    }
}

fn default_max_retries() -> u32 {
    1
}

fn default_initial_backoff_ms() -> u64 {
    100
}

fn default_total_request_timeout_ms() -> u64 {
    30_000
}

#[derive(Debug, Clone, Deserialize)]
pub struct ServerConfig {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,
    #[serde(default = "default_timeout_ms")]
    pub default_timeout_ms: u64,
}

fn default_host() -> String {
    "127.0.0.1".to_string()
}

fn default_port() -> u16 {
    8080
}

fn default_max_body_bytes() -> usize {
    DEFAULT_MAX_BODY_BYTES
}

fn default_timeout_ms() -> u64 {
    30_000
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ProviderConfig {
    Mock {
        #[serde(default)]
        delay_ms: u64,
        #[serde(default = "default_ok_status")]
        simulate_status: u16,
        #[serde(default)]
        simulate_stream_drop: bool,
        #[serde(default = "default_mock_response")]
        default_response: String,
    },
    Ollama {
        base_url: String,
        #[serde(default)]
        timeout_ms: Option<u64>,
    },
    Gemini {
        #[serde(default = "default_gemini_base_url")]
        base_url: String,
        api_key_env: String,
        #[serde(default)]
        timeout_ms: Option<u64>,
    },
}

fn default_gemini_base_url() -> String {
    "https://generativelanguage.googleapis.com".to_string()
}

fn default_ok_status() -> u16 {
    200
}

fn default_mock_response() -> String {
    "Hello from mock provider.".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct FallbackTarget {
    pub provider: String,
    pub upstream_model: String,
    #[serde(default)]
    pub input_price_per_1m_usd: Option<f64>,
    #[serde(default)]
    pub output_price_per_1m_usd: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub provider: String,
    pub upstream_model: String,
    #[serde(default)]
    pub fallbacks: Vec<FallbackTarget>,
    #[serde(default)]
    pub input_price_per_1m_usd: Option<f64>,
    #[serde(default)]
    pub output_price_per_1m_usd: Option<f64>,
}

/// SHA-256 digest of a gateway API key. Plaintext keys are never kept.
#[derive(Debug, Clone)]
pub struct HashedApiKey {
    pub digest: [u8; 32],
    pub hex: String,
}

impl HashedApiKey {
    pub fn from_raw(raw: &str) -> Self {
        let digest: [u8; 32] = Sha256::digest(raw.as_bytes()).into();
        let hex = encode_hex(&digest);
        Self { digest, hex }
    }
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[derive(Debug)]
pub enum ConfigError {
    Io(String),
    Parse(String),
    Validation(String),
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigError::Io(msg) => write!(f, "config I/O error: {msg}"),
            ConfigError::Parse(msg) => write!(f, "config parse error: {msg}"),
            ConfigError::Validation(msg) => write!(f, "config validation error: {msg}"),
        }
    }
}

impl std::error::Error for ConfigError {}

impl AppConfig {
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let content = fs::read_to_string(path)
            .map_err(|e| ConfigError::Io(format!("failed to read {}: {e}", path.display())))?;
        let config: AppConfig = toml::from_str(&content)
            .map_err(|e| ConfigError::Parse(format!("failed to parse TOML: {e}")))?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.providers.is_empty() {
            return Err(ConfigError::Validation(
                "at least one provider must be configured".to_string(),
            ));
        }
        if self.models.is_empty() {
            return Err(ConfigError::Validation(
                "at least one model alias must be configured".to_string(),
            ));
        }
        for (alias, model) in &self.models {
            if !self.providers.contains_key(&model.provider) {
                return Err(ConfigError::Validation(format!(
                    "model '{alias}' references unknown provider '{}'",
                    model.provider
                )));
            }
            for fb in &model.fallbacks {
                if !self.providers.contains_key(&fb.provider) {
                    return Err(ConfigError::Validation(format!(
                        "model '{alias}' references unknown fallback provider '{}'",
                        fb.provider
                    )));
                }
            }
        }
        if self.server.max_body_bytes == 0 {
            return Err(ConfigError::Validation(
                "server.max_body_bytes must be > 0".to_string(),
            ));
        }
        Ok(())
    }
}

/// Parses and validates comma-separated API keys from `GATEWAY_KEYS`.
/// Fails if empty or if any key is shorter than `MIN_API_KEY_BYTES`.
pub fn parse_api_keys(raw_env: &str) -> Result<Vec<HashedApiKey>, ConfigError> {
    let mut keys = Vec::new();
    for (idx, part) in raw_env.split(',').enumerate() {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.len() < MIN_API_KEY_BYTES {
            return Err(ConfigError::Validation(format!(
                "GATEWAY_KEYS entry #{} is too short ({} bytes; minimum is {} bytes)",
                idx + 1,
                trimmed.len(),
                MIN_API_KEY_BYTES
            )));
        }
        keys.push(HashedApiKey::from_raw(trimmed));
    }
    if keys.is_empty() {
        return Err(ConfigError::Validation(
            "GATEWAY_KEYS must contain at least one valid API key".to_string(),
        ));
    }
    Ok(keys)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_api_keys_rejects_empty() {
        assert!(parse_api_keys("").is_err());
        assert!(parse_api_keys("   ,  ").is_err());
    }

    #[test]
    fn parse_api_keys_rejects_short_key() {
        assert!(parse_api_keys("too-short-key").is_err());
    }

    #[test]
    fn parse_api_keys_accepts_multiple_valid_keys() {
        let k1 = "a".repeat(32);
        let k2 = "b".repeat(40);
        let raw = format!("{k1}, {k2}");
        let parsed = parse_api_keys(&raw).expect("valid keys should parse");
        assert_eq!(parsed.len(), 2);
        assert_ne!(parsed[0].hex, parsed[1].hex);
        assert_eq!(parsed[0].hex.len(), 64);
    }
}
