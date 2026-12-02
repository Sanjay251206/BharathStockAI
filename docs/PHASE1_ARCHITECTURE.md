# Phase 1 Architectural Decisions — BharatStock AI

## 1. Explicit Provenance & Non-Mixing of Adjusted vs Unadjusted Prices
- Every table carries `source`, `retrieval_timestamp`, `effective_date`, `publication_timestamp`, `data_frequency`, `units`, `missing_data_status`, and `adjustment_method`.
- Raw unadjusted prices are archived separately under `data/raw/market_data/source=<source>/`.
- Processed OHLCV records expose both `unadjusted_close` and `adjusted_close` alongside `adjustment_factor` and `adjustment_method`, preventing silent look-ahead or corporate-action mixing.

## 2. Primary Exchange Source vs Secondary Prototyping Adapter
- **Primary**: Official NSE endpoints (`EQUITY_L.csv`, `/api/historical/cm/equity`, `/api/corporates-corporateActions`) with cookie warm-up, rate limiting (`rate_limit_seconds`), and retry logic.
- **Secondary**: `yfinance` (`auto_adjust=False`) is supported only as a clearly labeled fallback (`source="yfinance_secondary"`, `is_official_source=False`) so prototyping is never blocked when NSE anti-bot rules reject automated API calls, while never misrepresenting secondary data as official exchange data.

## 3. Storage Architecture
- **Parquet** (`data/processed/market_data/*.parquet`, `data/processed/universe/nse_eq_universe.parquet`) for compact columnar time-series storage.
- **DuckDB** (`data/processed/bharatstock.duckdb`) exposing SQL views (`v_nse_universe`, `v_daily_ohlcv`) directly over Parquet via `read_parquet(..., union_by_name=true)` so analytical queries require zero duplicate ETL copies.
- **SQLite** (`data/processed/metadata.db`) tracking `ingestion_runs`, `ingestion_attempts`, and `data_freshness` with standard relational SQL easily portable to PostgreSQL.

## 4. Non-Destructive Validation
- `DataValidator` never fabricates or silently overwrites anomalous bars. Every check records severity (`error` vs `warning`), counts, and sample dates for auditability.
