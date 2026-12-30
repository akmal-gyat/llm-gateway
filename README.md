# llm-gateway

Proxy LLM berbasis Rust yang kompatibel dengan format OpenAI Chat Completions. Dibangun bertahap berdasarkan [docs/PRD.pdf](docs/PRD.pdf) dan keputusan desain di [docs/DECISIONS.md](docs/DECISIONS.md).

## Status Saat Ini: Milestone 3 (M3 — P1)

Yang sudah tersedia:
- `GET /health` (tanpa auth)
- `GET /v1/models` (wajib Bearer key)
- `GET /v1/stats` (wajib Bearer key; total request, `total_cost_usd` nullable + `unknown_cost_requests`, p50/p95 latensi, error rate, cache hit rate — khusus data milik API key peminta)
- `POST /v1/chat/completions` **non-streaming dan streaming SSE** (`stream=true`, diakhiri `data: [DONE]`, batal request upstream otomatis saat klien putus)
- **Fallback & retry terbatas (F6)**: tiap target fallback memiliki `provider`, `upstream_model`, dan harga sendiri; batas waktu total per request (`total_request_timeout_ms`); menghormati header `Retry-After` dan menambahkan jitter pada backoff; tidak pindah provider setelah stream mulai terkirim; 4xx non-429 tidak di-retry
- **Rate limit (F7)**: in-memory token bucket per `api_key_hash`, batas `requests_per_minute` di config (429 + header `Retry-After` jika melebihi batas). *Catatan: hanya untuk single instance dan reset saat restart.*
- Trait `Provider` dengan adapter **mock**, **Ollama**, dan **Gemini**
- Usage logging ke **PostgreSQL** via SQLx + migration otomatis (`migrations/0001_create_requests.sql`)
- Autentikasi multi-key lewat `GATEWAY_KEYS` (SHA-256 hash, perbandingan constant-time, minimal 32 byte per key)
- Graceful shutdown (Ctrl+C / SIGTERM), `Dockerfile`, dan `docker-compose.yml`

## Cara Menjalankan

### Lokal (tanpa Docker)
1. Salin file contoh:
   ```powershell
   Copy-Item config.example.toml config.toml
   Copy-Item .env.example .env
   ```
2. Isi `GATEWAY_KEYS` di `.env` dengan key acak minimal 32 byte (dipisah koma jika lebih dari satu).
3. Jalankan server:
   ```powershell
   cargo run
   ```

### Dengan Docker Compose (PostgreSQL + Gateway)
```bash
docker compose up --build
```

## Contoh Uji dengan `curl`

```bash
# Health check (tanpa auth)
curl http://127.0.0.1:8080/health

# Daftar model
curl -H "Authorization: Bearer <GATEWAY_KEY>" http://127.0.0.1:8080/v1/models

# Chat completions non-streaming (mock provider)
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer <GATEWAY_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model":"fast","stream":false,"messages":[{"role":"user","content":"Halo"}]}'

# Chat completions streaming SSE (mock provider)
curl -N -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer <GATEWAY_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model":"fast","stream":true,"messages":[{"role":"user","content":"Halo"}]}'
```

## Pengujian

```powershell
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

## Catatan Keamanan & Keterbatasan
- Secret hanya lewat environment variable; isi prompt tidak dicatat ke log.
- Plaintext API key tidak pernah disimpan atau di-log (hanya hash SHA-256).
- Fallback/retry, rate limit, dan `/v1/stats` akan dikerjakan di M3.
