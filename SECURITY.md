# Security Policy — BharatStock AI

## Local-First Security Architecture
BharatStock AI is designed as a **personal, local-first equity research platform** running on `127.0.0.1`. It never executes broker trades, never connects to brokerage credentials, and never requires paid cloud LLM API keys.

## Protections Implemented
1. **No Secrets in Source Control:** Runtime configuration overrides live in `.env` (gitignored). Only `.env.example` with empty/default placeholders is committed.
2. **Private Portfolio & Mutating Endpoint Protection:**
   - `/api/portfolio*`, `/api/risk`, `/api/settings/weights`, `/api/data/refresh`, and `/api/models/train` enforce `require_local_or_token`.
   - Without `BHARATSTOCK_API_TOKEN` configured, external non-loopback network callers are rejected (`HTTP 403`).
   - When `BHARATSTOCK_API_TOKEN` is set in `.env`, requests must supply a matching `Authorization: Bearer <token>` or `X-API-Key` header verified via `hmac.compare_digest`.
3. **Input Validation & Path-Traversal Prevention:**
   - Stock symbols are strictly validated against `^[A-Z0-9^][A-Z0-9^._-]{0,19}$` (`..`, `/`, `\` rejected) at both API and storage layers.
   - All SQL queries against SQLite use parameterized placeholders.
4. **HTTP Security Headers & Strict CORS:**
   - Responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Cache-Control: no-store` on private portfolio/risk routes.
5. **Local Data Privacy:** User portfolio databases (`*.db`), Parquet datasets (`*.parquet`), DuckDB files (`*.duckdb`), logs, and `.env` are excluded via `.gitignore`.

## Reporting a Vulnerability
If you discover a security issue in this repository, please open a private security advisory on GitHub rather than posting exploit details in public issues.
