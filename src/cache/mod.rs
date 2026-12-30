use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use tokio::sync::Mutex;
use tracing::warn;
use uuid::Uuid;

use crate::config::CacheConfig;
use crate::providers::ChatMessage;

/// Key components used to ensure semantic cache hits share the same context.
#[derive(Debug, Clone)]
pub struct CacheLookupContext {
    pub api_key_hash: String,
    pub model_alias: String,
    pub system_prompt_hash: String,
    pub history_hash: String,
    pub params_hash: String,
}

#[derive(Debug, Clone)]
pub struct CachedResponse {
    pub content: String,
    pub finish_reason: String,
    pub score: f32,
}

/// Computes SHA-256 hex digest of an arbitrary string.
pub fn sha256_hex(input: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(input.as_bytes());
    let mut out = String::with_capacity(digest.len() * 2);
    for &b in &digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Builds a Qdrant collection name that changes whenever embedding model or dimension changes.
pub fn collection_name_for(prefix: &str, model: &str, dim: usize) -> String {
    let sanitized: String = model
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    format!("{prefix}_{sanitized}_{dim}")
}

/// Splits messages into the prompt text to embed and the context hashes.
pub fn build_cache_context(
    api_key_hash: &str,
    model_alias: &str,
    messages: &[ChatMessage],
    temperature: Option<f32>,
    max_tokens: Option<u32>,
) -> (String, CacheLookupContext) {
    let mut system_parts = Vec::new();
    let mut history_parts = Vec::new();
    let mut last_user = String::new();

    for msg in messages {
        if msg.role == "system" {
            system_parts.push(msg.content.as_str());
        } else {
            history_parts.push(format!("{}:{}", msg.role, msg.content));
            if msg.role == "user" {
                last_user = msg.content.clone();
            }
        }
    }

    // History hash excludes the very last message so exact/similar last user turns can match.
    if !history_parts.is_empty() {
        history_parts.pop();
    }

    let system_prompt_hash = sha256_hex(&system_parts.join("\n"));
    let history_hash = sha256_hex(&history_parts.join("\n"));
    let params_hash = sha256_hex(&format!("t={temperature:?};m={max_tokens:?}"));

    let ctx = CacheLookupContext {
        api_key_hash: api_key_hash.to_string(),
        model_alias: model_alias.to_string(),
        system_prompt_hash,
        history_hash,
        params_hash,
    };

    (last_user, ctx)
}

/// Provider trait for generating prompt embeddings.
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    async fn embed(&self, text: &str) -> Result<Vec<f32>, String>;
}

/// Deterministic mock embedding provider for unit/integration tests and CI.
/// NOTE: Only verifies cache logic, NOT semantic similarity quality.
#[derive(Debug, Clone)]
pub struct MockEmbeddingProvider {
    pub dim: usize,
    pub fail: bool,
}

#[async_trait]
impl EmbeddingProvider for MockEmbeddingProvider {
    async fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
        if self.fail {
            return Err("simulated embedding failure".to_string());
        }
        let dim = self.dim.max(1);
        let mut vec = vec![0.0f32; dim];
        let normalized = text.trim().to_ascii_lowercase();
        for token in normalized.split_whitespace() {
            let digest = Sha256::digest(token.as_bytes());
            let idx = (usize::from(digest[0]) << 8 | usize::from(digest[1])) % dim;
            vec[idx] += 1.0;
        }
        let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut vec {
                *v /= norm;
            }
        }
        Ok(vec)
    }
}

/// Ollama embedding adapter using the official `POST /api/embed` endpoint
/// (supersedes the legacy `/api/embeddings` endpoint).
#[derive(Debug, Clone)]
pub struct OllamaEmbeddingProvider {
    base_url: String,
    model: String,
    client: Client,
}

impl OllamaEmbeddingProvider {
    pub fn new(base_url: String, model: String, timeout_ms: u64) -> Result<Self, String> {
        let client = Client::builder()
            .timeout(Duration::from_millis(timeout_ms))
            .build()
            .map_err(|e| format!("failed to build embedding HTTP client: {e}"))?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            model,
            client,
        })
    }
}

#[derive(Debug, Serialize)]
struct OllamaEmbedReq<'a> {
    model: &'a str,
    input: &'a str,
}

#[derive(Debug, Deserialize)]
struct OllamaEmbedResp {
    embeddings: Vec<Vec<f32>>,
}

#[async_trait]
impl EmbeddingProvider for OllamaEmbeddingProvider {
    async fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
        let url = format!("{}/api/embed", self.base_url);
        let resp = self
            .client
            .post(&url)
            .json(&OllamaEmbedReq {
                model: &self.model,
                input: text,
            })
            .send()
            .await
            .map_err(|e| format!("ollama embedding request failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("ollama embedding returned HTTP {}", resp.status()));
        }
        let parsed: OllamaEmbedResp = resp
            .json()
            .await
            .map_err(|e| format!("invalid ollama embedding JSON: {e}"))?;
        parsed
            .embeddings
            .into_iter()
            .next()
            .ok_or_else(|| "ollama /api/embed returned empty embeddings array".to_string())
    }
}

/// Storage backend for semantic cache entries (Qdrant or in-memory for tests).
#[async_trait]
pub trait CacheStore: Send + Sync {
    async fn search(
        &self,
        vector: &[f32],
        ctx: &CacheLookupContext,
        threshold: f32,
        now_secs: u64,
    ) -> Result<Option<CachedResponse>, String>;

    async fn upsert(
        &self,
        vector: Vec<f32>,
        ctx: &CacheLookupContext,
        content: String,
        finish_reason: String,
        expires_at: u64,
    ) -> Result<(), String>;
}

#[derive(Debug, Clone)]
struct MemoryEntry {
    vector: Vec<f32>,
    ctx: CacheLookupContext,
    content: String,
    finish_reason: String,
    expires_at: u64,
}

/// In-memory vector cache store for tests without requiring a running Qdrant server.
#[derive(Clone, Default)]
pub struct InMemoryCacheStore {
    entries: Arc<Mutex<Vec<MemoryEntry>>>,
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|y| y * y).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

#[async_trait]
impl CacheStore for InMemoryCacheStore {
    async fn search(
        &self,
        vector: &[f32],
        ctx: &CacheLookupContext,
        threshold: f32,
        now_secs: u64,
    ) -> Result<Option<CachedResponse>, String> {
        let guard = self.entries.lock().await;
        let mut best: Option<CachedResponse> = None;

        for e in guard.iter() {
            if e.expires_at <= now_secs {
                continue;
            }
            if e.ctx.api_key_hash != ctx.api_key_hash
                || e.ctx.model_alias != ctx.model_alias
                || e.ctx.system_prompt_hash != ctx.system_prompt_hash
                || e.ctx.history_hash != ctx.history_hash
                || e.ctx.params_hash != ctx.params_hash
            {
                continue;
            }
            let score = cosine_similarity(vector, &e.vector);
            if score >= threshold && best.as_ref().is_none_or(|b| score > b.score) {
                best = Some(CachedResponse {
                    content: e.content.clone(),
                    finish_reason: e.finish_reason.clone(),
                    score,
                });
            }
        }
        Ok(best)
    }

    async fn upsert(
        &self,
        vector: Vec<f32>,
        ctx: &CacheLookupContext,
        content: String,
        finish_reason: String,
        expires_at: u64,
    ) -> Result<(), String> {
        self.entries.lock().await.push(MemoryEntry {
            vector,
            ctx: ctx.clone(),
            content,
            finish_reason,
            expires_at,
        });
        Ok(())
    }
}

/// Qdrant REST API cache store.
#[derive(Clone)]
pub struct QdrantCacheStore {
    base_url: String,
    collection: String,
    dim: usize,
    client: Client,
}

impl QdrantCacheStore {
    pub fn new(
        base_url: String,
        collection: String,
        dim: usize,
        timeout_ms: u64,
    ) -> Result<Self, String> {
        let client = Client::builder()
            .timeout(Duration::from_millis(timeout_ms))
            .build()
            .map_err(|e| format!("failed to build Qdrant HTTP client: {e}"))?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            collection,
            dim,
            client,
        })
    }

    async fn ensure_collection(&self) -> Result<(), String> {
        let url = format!("{}/collections/{}", self.base_url, self.collection);
        let check = self.client.get(&url).send().await;
        if let Ok(resp) = check
            && resp.status().is_success()
        {
            return Ok(());
        }

        let body = json!({
            "vectors": {
                "size": self.dim,
                "distance": "Cosine"
            }
        });
        let resp = self
            .client
            .put(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("failed to create Qdrant collection: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!(
                "Qdrant create collection returned HTTP {}",
                resp.status()
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
struct QdrantSearchResp {
    #[serde(default)]
    result: Vec<QdrantScoredPoint>,
}

#[derive(Debug, Deserialize)]
struct QdrantScoredPoint {
    score: f32,
    #[serde(default)]
    payload: Option<QdrantPayload>,
}

#[derive(Debug, Deserialize)]
struct QdrantPayload {
    content: String,
    finish_reason: String,
    expires_at: u64,
}

#[async_trait]
impl CacheStore for QdrantCacheStore {
    async fn search(
        &self,
        vector: &[f32],
        ctx: &CacheLookupContext,
        threshold: f32,
        now_secs: u64,
    ) -> Result<Option<CachedResponse>, String> {
        let url = format!(
            "{}/collections/{}/points/search",
            self.base_url, self.collection
        );
        let body = json!({
            "vector": vector,
            "limit": 1,
            "score_threshold": threshold,
            "with_payload": true,
            "filter": {
                "must": [
                    { "key": "api_key_hash", "match": { "value": ctx.api_key_hash } },
                    { "key": "model_alias", "match": { "value": ctx.model_alias } },
                    { "key": "system_prompt_hash", "match": { "value": ctx.system_prompt_hash } },
                    { "key": "history_hash", "match": { "value": ctx.history_hash } },
                    { "key": "params_hash", "match": { "value": ctx.params_hash } }
                ]
            }
        });
        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Qdrant search failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("Qdrant search returned HTTP {}", resp.status()));
        }
        let parsed: QdrantSearchResp = resp
            .json()
            .await
            .map_err(|e| format!("invalid Qdrant search JSON: {e}"))?;

        if let Some(hit) = parsed.result.into_iter().next()
            && let Some(payload) = hit.payload
            && payload.expires_at > now_secs
        {
            return Ok(Some(CachedResponse {
                content: payload.content,
                finish_reason: payload.finish_reason,
                score: hit.score,
            }));
        }
        Ok(None)
    }

    async fn upsert(
        &self,
        vector: Vec<f32>,
        ctx: &CacheLookupContext,
        content: String,
        finish_reason: String,
        expires_at: u64,
    ) -> Result<(), String> {
        self.ensure_collection().await?;
        let url = format!("{}/collections/{}/points", self.base_url, self.collection);
        let point_id = Uuid::new_v4().to_string();
        let body = json!({
            "points": [{
                "id": point_id,
                "vector": vector,
                "payload": {
                    "api_key_hash": ctx.api_key_hash,
                    "model_alias": ctx.model_alias,
                    "system_prompt_hash": ctx.system_prompt_hash,
                    "history_hash": ctx.history_hash,
                    "params_hash": ctx.params_hash,
                    "content": content,
                    "finish_reason": finish_reason,
                    "expires_at": expires_at
                }
            }]
        });
        let resp = self
            .client
            .put(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Qdrant upsert failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("Qdrant upsert returned HTTP {}", resp.status()));
        }
        Ok(())
    }
}

/// Fail-open semantic cache facade used by the chat route.
#[derive(Clone)]
pub struct SemanticCache {
    enabled: bool,
    threshold: f32,
    ttl_secs: u64,
    collection: String,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    store: Option<Arc<dyn CacheStore>>,
}

impl Default for SemanticCache {
    fn default() -> Self {
        Self::disabled()
    }
}

impl SemanticCache {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            threshold: 0.92,
            ttl_secs: 3600,
            collection: String::new(),
            embedder: None,
            store: None,
        }
    }

    pub fn from_config(cfg: &CacheConfig) -> Result<Self, String> {
        if !cfg.enabled {
            return Ok(Self::disabled());
        }
        let collection = collection_name_for(
            &cfg.collection_prefix,
            &cfg.embedding_model,
            cfg.embedding_dim,
        );
        let embedder: Arc<dyn EmbeddingProvider> = match cfg.embedding_provider.as_str() {
            "mock" => Arc::new(MockEmbeddingProvider {
                dim: cfg.embedding_dim,
                fail: false,
            }),
            "ollama" => Arc::new(OllamaEmbeddingProvider::new(
                cfg.embedding_base_url.clone(),
                cfg.embedding_model.clone(),
                cfg.timeout_ms,
            )?),
            other => {
                return Err(format!("unsupported embedding_provider '{other}'"));
            }
        };
        let store: Arc<dyn CacheStore> = Arc::new(QdrantCacheStore::new(
            cfg.qdrant_url.clone(),
            collection.clone(),
            cfg.embedding_dim,
            cfg.timeout_ms,
        )?);
        Ok(Self {
            enabled: true,
            threshold: cfg.similarity_threshold,
            ttl_secs: cfg.ttl_secs,
            collection,
            embedder: Some(embedder),
            store: Some(store),
        })
    }

    pub fn with_components(
        enabled: bool,
        threshold: f32,
        ttl_secs: u64,
        collection: String,
        embedder: Arc<dyn EmbeddingProvider>,
        store: Arc<dyn CacheStore>,
    ) -> Self {
        Self {
            enabled,
            threshold,
            ttl_secs,
            collection,
            embedder: Some(embedder),
            store: Some(store),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn collection(&self) -> &str {
        &self.collection
    }

    /// Fail-open lookup: returns `None` on miss or any embedding/Qdrant error.
    pub async fn lookup(&self, prompt: &str, ctx: &CacheLookupContext) -> Option<CachedResponse> {
        if !self.enabled {
            return None;
        }
        let (embedder, store) = (self.embedder.as_ref()?, self.store.as_ref()?);
        let vector = match embedder.embed(prompt).await {
            Ok(v) => v,
            Err(err) => {
                warn!("semantic cache skipped (embedding error): {err}");
                return None;
            }
        };
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        match store.search(&vector, ctx, self.threshold, now_secs).await {
            Ok(hit) => hit,
            Err(err) => {
                warn!("semantic cache skipped (store search error): {err}");
                None
            }
        }
    }

    /// Fail-open store: logs warning and ignores errors if embedding/Qdrant fails.
    pub async fn store(
        &self,
        prompt: &str,
        ctx: &CacheLookupContext,
        content: &str,
        finish_reason: &str,
    ) {
        if !self.enabled {
            return;
        }
        let (Some(embedder), Some(store)) = (self.embedder.as_ref(), self.store.as_ref()) else {
            return;
        };
        let vector = match embedder.embed(prompt).await {
            Ok(v) => v,
            Err(err) => {
                warn!("semantic cache store skipped (embedding error): {err}");
                return;
            }
        };
        let expires_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs().saturating_add(self.ttl_secs))
            .unwrap_or(self.ttl_secs);
        if let Err(err) = store
            .upsert(
                vector,
                ctx,
                content.to_string(),
                finish_reason.to_string(),
                expires_at,
            )
            .await
        {
            warn!("semantic cache store skipped (store upsert error): {err}");
        }
    }
}
