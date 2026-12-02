# BharatStock AI

**Research-Grade Indian Stock Market Intelligence, Quantitative Analysis & AI Recommendation Platform**

BharatStock AI is a local-first, modular, explainable equity research platform for Indian NSE equities. It is designed strictly for personal investment research and education—it never executes trades, fabricates financial information, mixes adjusted/unadjusted prices, or claims certainty about future market returns.

---

## System Highlights

- **Data Governance (Phase 1):** NSE `EQUITY_L.csv` security universe, incremental OHLCV ingestion (official NSE primary + explicitly labeled `yfinance_secondary` fallback), corporate-action adjustment separation, non-destructive validation, Parquet + DuckDB (`v_nse_universe`, `v_daily_ohlcv`, `v_features`) + SQLite (`metadata.db`), and JSON/Markdown governance reports.
- **Causal Feature Engineering (Phase 2):** 65+ technical, quantitative, NIFTY 50 relative-strength, cross-sectional, and calendar features with warm-up NaN preservation and automated prefix-causality checks.
- **Fundamental & News Engines (Phases 3 & 5):** Income/balance/cashflow extraction, ROE/ROCE/margins, debt/liquidity, valuation multiples, same-industry peer comparison, NSE corporate announcements + RSS/news sentiment, and corporate event classification.
- **Technical, Quantitative & Market Regime (Phase 4):** Indicators (RSI, MACD, Bollinger, ATR, ADX, Stochastic, OBV, breakouts, candlesticks), Sharpe/Sortino/VaR/CVaR/Beta/Alpha, and Rule-based + GMM regime detection.
- **Multi-Horizon ML & SHAP (Phase 6):** Separate models for `5, 20, 60, 120, 252` trading sessions benchmarking Logistic Regression, Random Forest, HistGradientBoosting, XGBoost, LightGBM, and Platt-calibrated ensembles using purged chronological walk-forward CV (`embargo >= horizon`), untouched holdout evaluation, SHAP feature attributions, and PSI drift monitoring.
- **Recommendations, Scanner, Portfolio, Risk & Backtesting (Phases 7–10):** Configurable multi-factor scoring with mandatory data-quality gates, 11-category scanner + CSV export, local SQLite portfolio & risk alerts, and `t -> t+1` lagged backtester with full Indian delivery costs (STT, stamp duty, GST, brokerage, slippage).
- **FastAPI Backend, AI Research Assistant & React Terminal (Phases 11–13):** Full REST API + 13-page dark/light React TypeScript dashboard + evidence-grounded local AI assistant.

---

## Prerequisites & Environment Setup (Windows PowerShell)

- **Python:** 3.10+ (3.11 or 3.12 recommended)
- **Node.js:** 18+ (for React frontend)

```powershell
cd C:\Users\DELL\.gemini\antigravity\scratch\bharatstock-ai

# 1. Create & activate Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install Python dependencies
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -e .

# 3. Configure environment
Copy-Item .env.example .env

# 4. Install & build React frontend
Set-Location frontend
npm install
npm run build
Set-Location ..
```

---

## Execution Commands (Windows PowerShell)

### 1. Run Complete Ingestion + Feature Build + Fundamentals + News + ML Training + Backtest Pipeline
```powershell
.\.venv\Scripts\python.exe -m src.pipelines.full_pipeline
```
Options:
- `--symbols RELIANCE TCS INFY --years 5` — run on custom symbols/lookback
- `--skip-ingestion` — skip market download and retrain/recompute on existing Parquet
- `--try-nse-official` — attempt live NSE API before `yfinance_secondary` fallback

### 2. Run Phase 1 Data Pipeline Only
```powershell
.\.venv\Scripts\python.exe -m src.pipelines.phase1_pipeline
```

### 3. Run Automated Test Suite
```powershell
.\.venv\Scripts\python.exe -m pytest
```

### 4. Start the FastAPI Backend Server
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
API docs are available at `http://127.0.0.1:8000/docs`. If `frontend/dist` is built, the dashboard is also served directly at `http://127.0.0.1:8000/`.

### 5. Start the React Dev Server (Hot Reload)
In a second PowerShell terminal:
```powershell
cd C:\Users\DELL\.gemini\antigravity\scratch\bharatstock-ai\frontend
npm run dev
```
Open `http://localhost:5173`.

---

## Troubleshooting

- **NSE official HTTP 401/403:** NSE endpoints enforce strict anti-bot protections. The pipeline transparently logs primary errors in `data_quality` / `source_reliability_report` and falls back to `yfinance_secondary` (`allow_yfinance_secondary_fallback: true` in `configs/settings.yaml`).
- **Missing ML predictions:** Run `.\.venv\Scripts\python.exe -m src.pipelines.full_pipeline --skip-ingestion` (or click *Retrain All Horizons* in Model Performance) after ingesting at least 2 years of data.
- **252-session horizon skipped:** Requires sufficient historical depth beyond the 252-day target + walk-forward embargo; use `--years 5` (default in `configs/settings.yaml`).
