# BharatStock AI — Complete System Architecture

## Overview
BharatStock AI is a local-first, modular, evidence-based Indian equity research and quantitative analytics platform designed for personal investment research on Windows laptops without paid APIs or cloud dependencies.

## Integrated Architecture Flow
1. **Data Sources**:
   - Primary: Official NSE endpoints (`EQUITY_L.csv`, `/api/historical/cm/equity`, `/api/corporates-corporateActions`, `/api/corporate-announcements`) with rate-limiting and session cookie warm-up.
   - Secondary Market & Fundamentals: `yfinance` (`auto_adjust=False`) explicitly labeled `yfinance_secondary` / `yfinance_fundamentals_secondary` (`is_official_source=False`).
   - News/Events: NSE Corporate Announcements + Yahoo Finance ticker news + Google News RSS (`en-IN`).
2. **Data Acquisition & Validation (`src/data_ingestion/`, `src/data_validation/`)**:
   - Incremental historical updater (avoids redundant full redownloads).
   - Separate preservation of `unadjusted_close`, `adjusted_close`, `adjustment_factor`, and `adjustment_method`.
   - Non-destructive `DataValidator` checks for duplicates, OHLC consistency, positive prices, future-date leakage, mixed adjustment methods, extreme unexplained price jumps, calendar gaps, and staleness.
3. **Storage (`src/preprocessing/storage.py`)**:
   - **Parquet**: Immutable raw snapshots (`data/raw/`), validated OHLCV (`data/processed/market_data/`), and causal features (`data/processed/features/`).
   - **DuckDB** (`data/processed/bharatstock.duckdb`): Views `v_nse_universe`, `v_daily_ohlcv`, `v_features`.
   - **SQLite** (`data/processed/metadata.db`): Ingestion audit logs, data freshness, fundamentals cache, news articles, model registry, portfolio holdings/transactions, and backtest runs.
4. **Analytical Engines**:
   - **Technical (`src/technical_engine/`)**: Causal SMA, EMA, RSI, MACD, Bollinger Bands, ATR, ADX, Stochastic, OBV, support/resistance, breakouts, and candlestick patterns.
   - **Quantitative & Regime (`src/quantitative_engine/`)**: Sharpe, Sortino, Max Drawdown, Calmar, VaR/CVaR, Amihud illiquidity, NIFTY 50 relative strength/beta/alpha, plus Rule-based + 3-state GMM Market Regime Detection.
   - **Feature Engineering (`src/feature_engineering/`)**: Point-in-time feature panel with same-day cross-sectional ranks, calendar encodings, warm-up NaN preservation, and automated prefix-causality verification.
   - **Fundamentals (`src/fundamental_engine/`)**: Statements, growth, profitability (ROE/ROCE/margins), financial health, valuation, governance, same-industry peer comparison, and missing-safe category scoring.
   - **News & Sentiment (`src/sentiment_engine/`)**: Deduplicated financial news/announcements with lexicon+negation sentiment scoring and event classification.
5. **Machine Learning (`src/prediction_engine/`)**:
   - Separate models for horizons `5, 20, 60, 120, 252` trading sessions.
   - Benchmarks Logistic Regression, Random Forest, HistGradientBoosting, XGBoost, and LightGBM via expanding walk-forward CV with embargo `>= horizon`.
   - Platt probability calibration, empirical 80% return intervals, SHAP local/global explainability, and PSI feature drift monitoring.
6. **Recommendations, Scanner, Portfolio, Risk & Backtesting**:
   - `src/recommendation_engine/`: Configurable multi-factor scoring, mandatory data-quality/freshness gates, statistical Bull/Base/Bear scenarios, and 11-category scanner with CSV export.
   - `src/portfolio_engine/` & `src/risk_engine/`: Local SQLite holdings, P&L, concentration/correlation/liquidity/VaR alerts, and stress tests.
   - `backtesting/`: Long-only walk-forward simulator with `t -> t+1` execution lag and full Indian delivery transaction costs (brokerage, STT, exchange fee, SEBI fee, 18% GST, stamp duty, slippage).
7. **Serving & UI (`backend/`, `frontend/`, `src/explanation_engine/`)**:
   - FastAPI REST backend with Pydantic validation and background tasks.
   - React + TypeScript + Tailwind + Recharts 13-page research terminal + evidence-grounded AI Research Assistant.
