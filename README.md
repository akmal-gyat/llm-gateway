# llm-gateway

Proxy LLM berbasis Rust yang kompatibel dengan format OpenAI Chat Completions. Dibangun berdasarkan [docs/PRD.pdf](docs/PRD.pdf) dan keputusan desain di [docs/DECISIONS.md](docs/DECISIONS.md).

## Status: Milestone 1–5 Selesai (P0, P1, P2)

Fitur yang tersedia:
- **F1 Chat completions**: `POST /v1/chat/completions` kompatibel OpenAI, validasi 400, batas body 1 MB
- **F2 Streaming SSE**: `stream=true` meneruskan chunk segera dan diakhiri `data: [DONE]`; klien putus membatalkan request upstream
- **F3 Routing model**: `GET /v1/models` dan pemetaan alias di `config.toml`; alias tak dikenal mendapat 404
- **F4 Autentikasi**: multi-key lewat `GATEWAY_KEYS` (dipisah koma, minimal 32 byte), disimpan & di-log hanya sebagai hash SHA-256 dengan perbandingan constant-time
- **F5 Logging pemakaian**: tabel `requests` di PostgreSQL via SQLx + migration otomatis (`migrations/0001_create_requests.sql`); `cost_usd` bernilai `null` jika harga tidak diketahui
- **F6 Fallback & retry**: tiap target fallback punya `provider`, `upstream_model`, dan harga sendiri; batas waktu total `total_request_timeout_ms`; menghormati header `Retry-After` + jitter; tidak fallback setelah stream mulai terkirim; 4xx non-429 tidak di-retry
- **F7 Rate limit**: in-memory token bucket per `api_key_hash` (`requests_per_minute` di config), mengembalikan 429 + `Retry-After`. *Catatan: hanya untuk single instance dan reset saat restart.*
- **F8 Semantic cache**: Qdrant REST API dengan embedding provider dari config (`mock` deterministik untuk test/CI, `ollama` untuk demo). **Default mati** sampai threshold dievaluasi. Collection terpisah per model & dimensi embedding. Fail-open jika Qdrant/embedding gagal. Bisa dimatikan per request dengan header `X-Cache: off`.
- **F9 Statistik**: `GET /v1/stats` khusus data milik API key peminta (`total_requests`, `total_cost_usd` nullable + `unknown_cost_requests`, `p50_latency_ms`, `p95_latency_ms`, `error_rate`, `cache_hit_rate`)
- **F10 Evaluasi CLI**: `cargo run --bin eval -- --url http://127.0.0.1:8080 --api-key <KEY> --dataset eval/dataset.jsonl --models fast`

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

### Dengan Docker Compose (PostgreSQL + Qdrant + Gateway)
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

# Bypass semantic cache per request
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer <GATEWAY_KEY>" \
  -H "X-Cache: off" \
  -H "Content-Type: application/json" \
  -d '{"model":"fast","stream":false,"messages":[{"role":"user","content":"Halo"}]}'

# Streaming SSE
curl -N -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer <GATEWAY_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model":"fast","stream":true,"messages":[{"role":"user","content":"Halo"}]}'

# Statistik milik API key peminta
curl -H "Authorization: Bearer <GATEWAY_KEY>" http://127.0.0.1:8080/v1/stats
```

## Hasil Benchmark Nyata

Diukur dengan `cargo test --test m5_benchmark -- --nocapture` (in-process Axum router, mock provider tanpa delay, cache mati, debug build):

| Skenario | Total Request | Error | p50 | p95 | Target PRD |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 100 request bersamaan (`mock`) | 100 | 0 | `0.056 ms` | `0.135 ms` | p95 < 20 ms, 0 error |

*Catatan: pengukuran dilakukan secara in-process (tanpa overhead socket TCP/HTTP eksternal).*

## Pengujian

```powershell
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```
