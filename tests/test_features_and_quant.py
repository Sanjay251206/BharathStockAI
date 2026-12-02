"""Tests for Feature Engineering, Technical Indicators, Quantitative Metrics, and Regime Detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.feature_engineering.engine import FeatureEngine, verify_prefix_causality
from src.quantitative_engine.metrics import compute_quantitative_features, summarize_quantitative_metrics
from src.quantitative_engine.regime import classify_market_regime
from src.technical_engine.indicators import compute_technical_indicators, summarize_technical_signals
from src.utils.config import load_config


def _make_synthetic_ohlcv(symbol: str = "SYNTH", n: int = 260, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n).strftime("%Y-%m-%d")
    rets = rng.normal(0.0005, 0.015, size=n)
    close = 1000.0 * np.cumprod(1.0 + rets)
    open_px = close * (1.0 + rng.normal(0.0, 0.004, size=n))
    high = np.maximum(open_px, close) * (1.0 + np.abs(rng.normal(0.003, 0.004, size=n)))
    low = np.minimum(open_px, close) * (1.0 - np.abs(rng.normal(0.003, 0.004, size=n)))
    vol = rng.integers(100_000, 900_000, size=n).astype(float)
    return pd.DataFrame({
        "symbol": symbol,
        "exchange": "NSE",
        "date": dates,
        "open": open_px,
        "high": high,
        "low": low,
        "unadjusted_close": close,
        "adjusted_close": close,
        "adjustment_factor": 1.0,
        "volume": vol,
    })


def test_technical_indicators_and_warmup_preservation() -> None:
    df = _make_synthetic_ohlcv(n=260)
    tech = compute_technical_indicators(df)

    # Warm-up NaNs must be preserved (no backward fill)
    assert pd.isna(tech["sma_50"].iloc[0])
    assert pd.isna(tech["sma_200"].iloc[100])
    assert pd.notna(tech["sma_200"].iloc[-1])

    rsi_valid = tech["rsi_14"].dropna()
    assert ((rsi_valid >= 0.0) & (rsi_valid <= 100.0)).all()

    summary = summarize_technical_signals(tech)
    assert summary["available"] is True
    assert 0.0 <= summary["technical_score"] <= 100.0


def test_zero_future_data_leakage_prefix_causality() -> None:
    stock = _make_synthetic_ohlcv("RELIANCE", n=200, seed=11)
    bench = _make_synthetic_ohlcv("^NSEI", n=200, seed=22)
    assert verify_prefix_causality(stock, benchmark_df=bench, cutoff_idx=-15) is True


def test_quantitative_metrics_and_market_regime(tmp_path) -> None:
    stock = _make_synthetic_ohlcv("TCS", n=260, seed=3)
    bench = _make_synthetic_ohlcv("^NSEI", n=260, seed=5)
    quant = compute_quantitative_features(stock, benchmark_df=bench)
    summary = summarize_quantitative_metrics(quant)

    assert summary["available"] is True
    assert summary["max_drawdown"] <= 0.0
    assert summary["var_95_daily"] >= summary["cvar_95_daily"]
    assert summary["beta_60d"] is not None

    regime = classify_market_regime(bench, symbol="^NSEI", breadth_adv_ratio=0.65)
    assert regime.trend_regime in {"Bullish", "Bearish", "Sideways"}
    assert regime.volatility_regime in {"High Volatility", "Normal Volatility", "Low Volatility"}
    assert regime.risk_appetite in {"Risk-On", "Neutral", "Risk-Off"}
    assert len(regime.explanation) >= 2

    cfg = load_config(project_root=tmp_path)
    fe = FeatureEngine(cfg)
    panel, meta = fe.build_universe_features({"TCS": stock}, benchmark_df=bench, save_parquet=True)
    assert meta["causality_all_passed"] is True
    assert not panel.empty
    assert (tmp_path / "data" / "processed" / "features" / "features_panel.parquet").exists()
