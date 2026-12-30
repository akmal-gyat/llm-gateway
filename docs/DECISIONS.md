# Architectural Decisions — llm-gateway

Keputusan desain yang disepakati sebelum implementasi M1 (30 Desember 2026).

## 1. Lokasi PRD
- PRD dipindahkan dari `PRD-llm-gateway.pdf` ke `docs/PRD.pdf` (dipindahkan, bukan disalin) agar hanya ada satu sumber kebenaran.

## 2. Adapter OpenAI
- M1–M3 hanya mengimplementasikan adapter **Gemini**, **Ollama**, dan **mock**.
- Adapter **OpenAI** ditunda sampai seluruh fitur P0 dan P1 selesai.
- Trait `Provider` dirancang agar adapter OpenAI dapat ditambahkan nanti tanpa mengubah router.

## 3. Embedding & Semantic Cache (M4)
- Provider dan model embedding diatur lewat konfigurasi:
  - **Ollama** untuk demo lokal.
  - **Mock deterministik** untuk unit/integration test dan CI (hanya menguji logika, bukan mengukur kualitas semantic cache).
  - **Gemini** opsional belakangan.
- Semantic cache **default mati** sampai threshold dievaluasi.
- Jika model atau dimensi embedding berubah, gunakan collection Qdrant terpisah.
- Jika embedding atau Qdrant gagal, **lewati cache** dan tetap layani request ke provider (fail-open).

## 4. Rate Limit (M3)
- Menggunakan **in-memory token bucket** per `api_key_hash`, batas diatur lewat konfigurasi.
- Dicatat di README bahwa implementasi ini hanya untuk **single instance** dan state-nya reset saat restart.

## 5. API Key & Autentikasi (F4)
- Mendukung banyak key lewat environment variable `GATEWAY_KEYS`, dipisah koma.
- Hanya hash **SHA-256** dari key yang disimpan di memori dan dicatat ke log (plaintext key tidak pernah disimpan/di-log).
- Perbandingan hash dilakukan secara **constant-time**.
- Setiap key minimal **32 byte**; gateway **gagal start** jika `GATEWAY_KEYS` kosong atau ada key yang terlalu pendek.
- Cache, rate limit, dan log dipisah per `api_key_hash`. Endpoint `GET /v1/stats` hanya menampilkan data milik key yang meminta.

## 6. Model Default & Harga
- Dicek dari dokumentasi resmi saat implementasi.
- Untuk Ollama digunakan model kecil yang ringan sebagai contoh di `config.example.toml`.
- Tanggal pengecekan harga dicantumkan sebagai komentar di `config.example.toml`.
- Harga yang tidak diketahui ditulis `null` (atau dihilangkan / `Option`), tidak pernah ditebak.
