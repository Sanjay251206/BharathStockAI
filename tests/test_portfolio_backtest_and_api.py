"""Tests for Portfolio, Risk Management, Backtesting bias controls, and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.app.api.routes import set_platform
from backend.app.core.platform import PlatformContext
from backend.app.main import app
from backtesting.engine import BacktestConfig, BacktestEngine, compute_indian_delivery_cost
from src.feature_engineering.engine import FeatureEngine
from src.portfolio_engine.manager import PortfolioManager
from src.preprocessing.storage import StorageManager
from src.risk_engine.analyzer import RiskAnalyzer
from src.utils.config import BacktestCostSettings, load_config


def _setup_workspace(tmp_path: Path) -> PlatformContext:
    rng = np.random.default_rng(42)
    n = 140
    dates = pd.bdate_range("2025-05-01", periods=n).strftime("%Y-%m-%d")

    cfg = load_config(project_root=tmp_path)
    storage = StorageManager(cfg)

    for sym, drift in [("RELIANCE", 0.001), ("TCS", 0.0005), ("^NSEI", 0.0004)]:
        rets = rng.normal(drift, 0.012, size=n)
        close = 1000.0 * np.cumprod(1.0 + rets)
        df = pd.DataFrame({
            "symbol": sym,
            "exchange": "NSE",
            "date": dates,
            "open": close * 0.995,
            "high": close * 1.01,
            "low": close * 0.99,
            "unadjusted_close": close,
            "adjusted_close": close,
            "adjustment_factor": 1.0,
            "volume": rng.integers(100_000, 400_000, size=n).astype(float),
            "source": "test_fixture",
            "is_official_source": True,
            "retrieval_timestamp": "2026-12-01T00:00:00+00:00",
            "effective_date": dates,
            "publication_timestamp": dates,
            "data_frequency": "1d",
            "units": "INR",
            "missing_data_status": "complete",
            "adjustment_method": "unadjusted",
        })
        storage.write_processed_symbol_parquet(df, sym)

    storage.refresh_duckdb_views()
    ctx = PlatformContext(cfg)
    ctx.load_feature_panel()
    return ctx


def test_backtest_costs_and_no_lookahead_lag(tmp_path: Path) -> None:
    ctx = _setup_workspace(tmp_path)
    panel = ctx.load_feature_panel()
    bench = ctx.storage.load_symbol_ohlcv("^NSEI")

    cost = compute_indian_delivery_cost(100_000.0, "BUY", BacktestCostSettings())
    assert cost > 150.0  # includes STT, stamp duty, brokerage, GST, slippage

    bt = BacktestEngine(ctx.config)
    res1 = bt.run_backtest(panel, benchmark_df=bench, bt_cfg=BacktestConfig(strategy="sma_crossover"), persist=True)
    assert res1["metrics"]["total_transaction_costs_inr"] >= 0.0
    assert len(res1["equity_curve"]) == panel["date"].nunique()

    # Mutate ONLY the final date's price; earlier equity curve must remain bit-for-bit identical
    panel_mod = panel.copy()
    last_dt = panel_mod["date"].max()
    panel_mod.loc[panel_mod["date"] == last_dt, "adjusted_close"] *= 1.5
    res2 = bt.run_backtest(panel_mod, benchmark_df=bench, bt_cfg=BacktestConfig(strategy="sma_crossover"), persist=False)
    assert res1["equity_curve"][:-1] == res2["equity_curve"][:-1]


def test_portfolio_risk_and_fastapi_endpoints(tmp_path: Path) -> None:
    ctx = _setup_workspace(tmp_path)
    set_platform(ctx)

    pm = PortfolioManager(ctx.config, storage=ctx.storage)
    pm.add_or_update_holding("RELIANCE", 10, 950.0, "2025-06-01", transaction_cost=50.0)
    pm.add_or_update_holding("TCS", 5, 1000.0, "2025-06-05", transaction_cost=30.0)
    analytics = pm.compute_portfolio_analytics()
    assert analytics["has_holdings"] is True
    assert len(analytics["holdings"]) == 2
    assert len(analytics["correlation_matrix"]["symbols"]) == 2

    risk = RiskAnalyzer.analyze_portfolio_risk(analytics)
    assert risk["overall_risk_level"] in {"Low", "Moderate", "Elevated", "High"}

    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/market/overview").status_code == 200
    assert client.get("/api/scanner").status_code == 200
    assert client.get("/api/stocks/RELIANCE").status_code == 200
    assert client.get("/api/stocks/RELIANCE/history").status_code == 200
    assert client.get("/api/recommendations").status_code == 200
    assert client.get("/api/portfolio").status_code == 200
    assert client.get("/api/risk").status_code == 200
    assert client.get("/api/data-quality").status_code == 200
    assert client.get("/api/models/performance").status_code == 200
    assert client.get("/api/settings").status_code == 200

    bt_resp = client.post("/api/backtest", json={"strategy": "relative_strength", "max_positions": 2})
    assert bt_resp.status_code == 200

    ask_resp = client.post("/api/assistant/query", json={"query": "Analyze RELIANCE"})
    assert ask_resp.status_code == 200
    assert "RELIANCE" in ask_resp.json()["answer_markdown"]
