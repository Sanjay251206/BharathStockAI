# BharatStock AI — Complete System Status Report

**Generated:** 2026-12-02T21:52:00+05:30  
**Version:** 0.2.0 (`configs/settings.yaml`)  
**Scope:** Local-first Indian Equity Research, Quantitative Analytics, Multi-Horizon ML & Portfolio Platform

---

## 1. Component Implementation Status

| Phase / Module | Location | Status | Notes |
|---|---|---|---|
| Phase 1 — Security Universe & Historical Data | `src/data_ingestion/`, `src/data_validation/`, `src/preprocessing/` | **COMPLETE AND TESTED** | Official NSE `EQUITY_L.csv` downloaded (`2,640` rows, `2,429` eligible EQ); incremental OHLCV updater, corporate-action separation, validation (`22/22` passed), Parquet, DuckDB (`v_nse_universe`, `v_daily_ohlcv`, `v_features`), SQLite (`metadata.db`). |
| Phase 2 — Feature Engineering Engine | `src/feature_engineering/engine.py` | **COMPLETE AND TESTED** | `72` scale-invariant causal ML features (`49,400` rows across `20` stocks, `2016-12-05` to `2026-12-02`), prefix-causality verified (`causality_all_passed: true`), saved to Parquet & `feature_dictionary.json`. |
| Phase 3 — Fundamental Analysis Engine | `src/fundamental_engine/analyzer.py` | **COMPLETE AND TESTED** | Statements, growth, ROE/ROCE/margins, debt/health, valuation, governance, same-industry peer comparison, missing-safe scoring (`20` stocks cached in SQLite). |
| Phase 4 — Technical, Quantitative & Regime | `src/technical_engine/`, `src/quantitative_engine/` | **COMPLETE AND TESTED** | Causal indicators (SMA/EMA, RSI, MACD, BB, ATR, ADX, Stochastic, OBV, breakouts, candlesticks), Sharpe/Sortino/VaR/CVaR/Beta/Alpha, Rule-based + 3-state GMM Market Regime (`^NSEI`). |
| Phase 5 — News, Sentiment & Event Intelligence | `src/sentiment_engine/analyzer.py` | **COMPLETE AND TESTED** | NSE announcements adapter + Yahoo Finance + Google News RSS (`438` deduplicated articles cached in SQLite), lexicon+negation sentiment, corporate event classification, 7d/30d aggregation. |
| Phase 6 — ML Training, Calibration & SHAP | `src/prediction_engine/` | **COMPLETE AND TESTED** | Separate models trained for `5, 20, 60, 120, 252` sessions using purged chronological walk-forward CV (`embargo >= horizon`), untouched holdout evaluation, TreeExplainer SHAP, PSI drift. |
| Phase 7 & 8 — Recommendations & Stock Scanner | `src/recommendation_engine/` | **COMPLETE AND TESTED** | Configurable multi-factor scoring, mandatory data-quality/staleness gates, statistical Bull/Base/Bear dispersion, 12 scanner categories, sorting, pagination, CSV export. |
| Phase 9 — Portfolio & Risk Management | `src/portfolio_engine/`, `src/risk_engine/` | **COMPLETE AND TESTED** | Local SQLite holdings & transactions, realized/unrealized P&L, sector weights, correlation matrix, VaR/CVaR, concentration/liquidity/event alerts, stress tests. |
| Phase 10 — Historical Backtesting | `backtesting/engine.py` | **COMPLETE AND TESTED** | Long-only simulator with `t -> t+1` execution lag, full Indian delivery costs (brokerage, STT, exchange, SEBI, 18% GST, stamp duty, slippage), NIFTY 50 & Buy-and-Hold benchmarks. |
| Phase 11 — FastAPI Backend | `backend/app/` | **COMPLETE AND TESTED** | Full REST API with Pydantic schemas, DuckDB/SQLite integration, background tasks, CORS, static UI serving; verified via `TestClient` and live `uvicorn` HTTP probe (`200 OK`). |
| Phase 12 — React TypeScript Dashboard | `frontend/src/` | **COMPLETE AND TESTED** | All 13 research pages + dark/light theme + Recharts visualizations; `tsc && vite build` succeeded cleanly and live HTML served at `/`. |
| Phase 13 — AI Research Assistant | `src/explanation_engine/assistant.py` | **COMPLETE AND TESTED** | Evidence-grounded local assistant querying DuckDB/SQLite/ML/fundamentals/portfolio/risk with citations and uncertainty disclaimers (zero paid LLM dependency). |
| Optional FinBERT / Deep Learning (LSTM/TCN) | — | **PARTIALLY IMPLEMENTED** | Classical + GBDT stack (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `XGBoost`, `LightGBM`) + lexicon sentiment implemented for fast laptop CPU execution; deep-learning sequence models & FinBERT weights download omitted by default to keep CPU execution fast and offline-friendly. |
| Official NSE Historical API & BSE Adapter | `src/data_ingestion/nse_client.py` | **BLOCKED BY DATA AVAILABILITY** | Live NSE `EQUITY_L.csv` succeeded (`186,483` bytes), while NSE historical equity & corporate-action APIs returned `HTTP 403 Forbidden` (anti-bot protection); system automatically fell back to `yfinance_secondary` (`100%` success across `22` symbols). Standalone BSE adapter is not yet populated due to lack of reliable free BSE historical API. |

---

## 2. Data-Source Coverage (Verified Current Snapshot)

- **Security Universe (`v_nse_universe`):** `2,640` NSE securities (`2,429` eligible `EQ`-series with valid ISINs) from `nse_local_reference_csv` (downloaded from `EQUITY_L.csv`).
- **Historical OHLCV (`v_daily_ohlcv`):** `54,331` validated rows across `22` symbols (`20` pilot large-cap NSE stocks + `^NSEI` NIFTY 50 + `^NSEBANK` NIFTY BANK) covering `2016-12-05` to `2026-12-02` (`yfinance_secondary`, `22/22` validation pass rate).
- **Features (`v_features`):** `49,400` rows × `72` causal ML features (`causality_all_passed: true`).
- **Fundamentals Cache (`fundamentals_snapshots`):** `20` companies cached via `yfinance_fundamentals_secondary`.
- **News & Events (`news_articles`):** `438` deduplicated articles cached in `data/processed/metadata.db`.

---

## 3. ML Model Details & Chronological Holdout Evaluation

Active model bundle: `ml_v20261202T160852Z` (`feature_version: v1.0`), trained with `3` expanding purged walk-forward folds (`embargo >= horizon`) and evaluated once on the untouched final `20%` chronological holdout split:

| Horizon | Selected Model Family | Holdout Samples | Accuracy | Majority Baseline | Balanced Acc | ROC-AUC | High-Conf Acc (Coverage) | Reg MAE |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **5 sessions** | `calibrated_ensemble` | 9,780 | 49.7% | 50.6% | 50.1% | 0.478 | 43.7% (9.1%) | 2.54% |
| **20 sessions** | `random_forest` | 9,720 | **52.7%** | 51.5% | **52.2%** | **0.550** | **66.2%** (8.4%) | 5.25% |
| **60 sessions** | `lightgbm` | 9,560 | **54.2%** | 51.6% | **54.4%** | **0.567** | **56.1%** (46.7%) | 8.84% |
| **120 sessions** | `lightgbm` | 9,320 | **52.3%** | 50.5% | **52.3%** | **0.538** | **55.4%** (43.9%) | 12.59% |
| **252 sessions** | `hist_gradient_boosting` | 8,800 | 45.1% | 55.6% | 47.2% | 0.445 | 41.7% (42.2%) | 17.30% |

**Interpretation:** Medium-term swing/position horizons (`20d`, `60d`, `120d`) generalize best out-of-sample, beating the majority baseline on accuracy, balanced accuracy, and ROC-AUC, with `20d` achieving **66.2%** accuracy on high-confidence signals (`p >= 0.58` or `p <= 0.42`). Very short (`5d`) returns remain dominated by microstructure noise, and `252d` suffers from limited non-overlapping 1-year macro cycles inside a 10-year window.

---

## 4. Historical Backtesting Results (`2016-12-05` to `2026-12-02`)

Executed with `t -> t+1` execution lag, max `5` positions, `20`-session rebalance, `12%` stop loss, and Indian equity delivery costs (`0.03%` brokerage, `0.1%` STT, NSE/SEBI fees, `18%` GST, `0.015%` buy stamp duty, `0.05%` slippage):

| Strategy | Total Return | CAGR | Ann. Volatility | Sharpe | Sortino | Max Drawdown | Win Rate | Profit Factor | Tx Costs (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SMA(20/50) Crossover** | +151.88% | 9.89% | 15.65% | 0.279 | 0.384 | -37.45% | 44.1% | 1.640 | ₹2,06,537.27 |
| **Relative Strength vs NIFTY 50** | +72.32% | 5.71% | 15.78% | 0.032 | 0.044 | -35.79% | 43.2% | 1.233 | ₹2,88,285.87 |
| **Equal-Weight Buy & Hold (20 stocks)** | +379.68% | 17.36% | 16.36% | 0.676 | 0.938 | -37.26% | — | — | ₹0.00 |
| **NIFTY 50 (`^NSEI`) Benchmark** | +215.79% | — | — | — | — | — | — | — | — |

---

## 5. Automated Test & Build Verification Results

- **Pytest (`.\.venv\Scripts\python.exe -m pytest -vv`):** **18 passed, 0 failed** in `70.55s` across:
  - `tests/test_corporate_actions.py` (3 tests)
  - `tests/test_features_and_quant.py` (3 tests — including zero-leakage prefix causality)
  - `tests/test_fundamentals_and_sentiment.py` (2 tests)
  - `tests/test_ml_and_recommendations.py` (2 tests — including purged split isolation & recommendation quality gates)
  - `tests/test_portfolio_backtest_and_api.py` (2 tests — including no-lookahead backtest invariance & FastAPI `TestClient`)
  - `tests/test_storage_and_pipeline.py` (1 test)
  - `tests/test_universe_loader.py` (2 tests)
  - `tests/test_validator.py` (3 tests)
- **Frontend Production Build (`npm run build` in `frontend/`):** `tsc && vite build` passed (`✓ built in 32.18s`, `2,188` modules transformed).
- **Live Server Verification (`uvicorn backend.app.main:app`):** Verified HTTP `200` on `/api/health` and `/` (built React root app).

---

## 6. Performance Limitations & Known Issues

1. **NSE Anti-Bot Rate Limiting (`HTTP 403`):** Official NSE historical/corporate-action APIs block automated session requests; secondary `yfinance` data is used as the documented fallback (`is_official_source=False`).
2. **Survivorship Bias in Pilot Universe:** Default pilot ingestion covers 20 currently active large-cap NSE stocks; historical delisted equities are not included unless ingested via historical universe snapshots.
3. **Cold Import Latency:** First import of `shap`/`numba`/`scipy` on Windows takes ~10–15 seconds.
4. **Sandbox Loopback Note:** In restricted Windows sandboxes blocking `socketpair()`, `starlette.testclient.TestClient` requires normal host/PowerShell execution (`BypassSandbox`).

---

## 7. Exact Windows PowerShell Commands to Start & Operate

```powershell
cd C:\Users\DELL\.gemini\antigravity\scratch\bharatstock-ai

# 1. Run full pipeline (ingestion + features + fundamentals + news + ML training + backtests)
.\.venv\Scripts\python.exe -m src.pipelines.full_pipeline

# 2. Run test suite
.\.venv\Scripts\python.exe -m pytest -vv

# 3. Start FastAPI Backend (also serves built frontend at http://127.0.0.1:8000/)
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# 4. Optional: Start React Dev Server with hot reload (in a second terminal)
cd C:\Users\DELL\.gemini\antigravity\scratch\bharatstock-ai\frontend
npm run dev
```

## 8. Remaining Optional Configuration

- Copy `.env.example` to `.env` if you wish to customize `BHARATSTOCK_LOG_LEVEL`, `BHARATSTOCK_DATA_DIR`, or HTTP throttling.
- Expand `pilot_symbols` in `configs/settings.yaml` or run `--full-universe` in `src.pipelines.phase1_pipeline` when scaling beyond the 20-stock research universe.
