"""Feature Engineering Engine (Phase 2) for BharatStock AI.

Combines strictly causal technical, quantitative, NIFTY 50 relative-strength,
cross-sectional, and calendar features. Preserves warm-up NaNs (never backward
fills or fabricates missing history), exports a documented feature dictionary,
and persists processed feature tables in Parquet.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.quantitative_engine.metrics import compute_quantitative_features
from src.technical_engine.indicators import compute_technical_indicators
from src.utils.config import AppConfig

logger = logging.getLogger("bharatstock.feature_engineering")

FEATURE_DICTIONARY: list[dict[str, Any]] = [
    # Returns
    {"name": "ret_1d", "category": "returns", "warmup": 1, "description": "1-session adjusted close return"},
    {"name": "ret_5d", "category": "returns", "warmup": 5, "description": "5-session adjusted close return"},
    {"name": "ret_10d", "category": "returns", "warmup": 10, "description": "10-session adjusted close return"},
    {"name": "ret_20d", "category": "returns", "warmup": 20, "description": "20-session adjusted close return"},
    {"name": "ret_60d", "category": "returns", "warmup": 60, "description": "60-session adjusted close return"},
    {"name": "ret_120d", "category": "returns", "warmup": 120, "description": "120-session adjusted close return"},
    {"name": "ret_252d", "category": "returns", "warmup": 252, "description": "252-session adjusted close return"},
    {"name": "log_ret_1d", "category": "returns", "warmup": 1, "description": "1-session log return on adjusted close"},
    # Trend
    {"name": "price_to_sma_10", "category": "trend", "warmup": 10, "description": "Price / SMA(10) - 1"},
    {"name": "price_to_sma_20", "category": "trend", "warmup": 20, "description": "Price / SMA(20) - 1"},
    {"name": "price_to_sma_50", "category": "trend", "warmup": 50, "description": "Price / SMA(50) - 1"},
    {"name": "price_to_sma_100", "category": "trend", "warmup": 100, "description": "Price / SMA(100) - 1"},
    {"name": "price_to_sma_200", "category": "trend", "warmup": 200, "description": "Price / SMA(200) - 1"},
    {"name": "price_to_ema_12", "category": "trend", "warmup": 12, "description": "Price / EMA(12) - 1"},
    {"name": "price_to_ema_26", "category": "trend", "warmup": 26, "description": "Price / EMA(26) - 1"},
    {"name": "price_to_ema_50", "category": "trend", "warmup": 50, "description": "Price / EMA(50) - 1"},
    {"name": "sma_20_50_cross", "category": "trend", "warmup": 50, "description": "(SMA20 - SMA50) / SMA50"},
    {"name": "sma_50_200_cross", "category": "trend", "warmup": 200, "description": "(SMA50 - SMA200) / SMA200"},
    {"name": "ema_12_26_cross", "category": "trend", "warmup": 26, "description": "(EMA12 - EMA26) / EMA26"},
    {"name": "sma_20_slope_5d", "category": "trend", "warmup": 25, "description": "5-session % slope of SMA(20)"},
    {"name": "sma_50_slope_10d", "category": "trend", "warmup": 60, "description": "10-session % slope of SMA(50)"},
    {"name": "trend_direction", "category": "trend", "warmup": 200, "description": "Discrete trend state (+1/-1/0)"},
    # Momentum
    {"name": "rsi_14", "category": "momentum", "warmup": 14, "description": "Wilder RSI (14)"},
    {"name": "macd_hist_norm", "category": "momentum", "warmup": 35, "description": "MACD histogram normalized by price"},
    {"name": "roc_5", "category": "momentum", "warmup": 5, "description": "5-session rate of change (%)"},
    {"name": "roc_10", "category": "momentum", "warmup": 10, "description": "10-session rate of change (%)"},
    {"name": "roc_20", "category": "momentum", "warmup": 20, "description": "20-session rate of change (%)"},
    {"name": "roc_60", "category": "momentum", "warmup": 60, "description": "60-session rate of change (%)"},
    {"name": "momentum_score_raw", "category": "momentum", "warmup": 60, "description": "Weighted multi-horizon ROC composite"},
    {"name": "adx_14", "category": "momentum", "warmup": 28, "description": "Average Directional Index (14)"},
    {"name": "stoch_k_14", "category": "momentum", "warmup": 14, "description": "Stochastic %K (14)"},
    # Volatility & Range
    {"name": "ann_volatility_10d", "category": "volatility", "warmup": 10, "description": "10d annualized log-return volatility"},
    {"name": "ann_volatility_20d", "category": "volatility", "warmup": 20, "description": "20d annualized log-return volatility"},
    {"name": "ann_volatility_60d", "category": "volatility", "warmup": 60, "description": "60d annualized log-return volatility"},
    {"name": "atr_pct_14", "category": "volatility", "warmup": 14, "description": "ATR(14) / adjusted_close"},
    {"name": "bb_bandwidth", "category": "volatility", "warmup": 20, "description": "Bollinger Band width (20,2)"},
    {"name": "bb_pct_b", "category": "volatility", "warmup": 20, "description": "Bollinger %B position within bands"},
    {"name": "intraday_range_pct", "category": "volatility", "warmup": 1, "description": "(High - Low) / Close"},
    {"name": "close_location_value", "category": "volatility", "warmup": 1, "description": "Close position inside daily H-L range"},
    # Volume & Liquidity
    {"name": "relative_volume_20", "category": "volume", "warmup": 20, "description": "Volume / Volume SMA(20)"},
    {"name": "volume_change_5d", "category": "volume", "warmup": 20, "description": "5d avg volume vs 20d avg volume"},
    {"name": "obv_trend", "category": "volume", "warmup": 20, "description": "Normalized OBV deviation from 20d SMA"},
    {"name": "price_volume_corr_20", "category": "volume", "warmup": 20, "description": "20d rolling correlation of return and volume"},
    {"name": "amihud_illiquidity_20d", "category": "liquidity", "warmup": 20, "description": "20d Amihud illiquidity ratio"},
    # Risk & Drawdown
    {"name": "rolling_drawdown_60d", "category": "risk", "warmup": 20, "description": "Drawdown from 60d rolling high"},
    {"name": "rolling_drawdown_252d", "category": "risk", "warmup": 20, "description": "Drawdown from 252d rolling high"},
    {"name": "dist_to_52w_high", "category": "risk", "warmup": 60, "description": "Distance to trailing 252d high"},
    {"name": "dist_to_52w_low", "category": "risk", "warmup": 60, "description": "Distance above trailing 252d low"},
    {"name": "rolling_sharpe_60d", "category": "risk", "warmup": 40, "description": "60d annualized rolling Sharpe ratio"},
    {"name": "rolling_sharpe_252d", "category": "risk", "warmup": 40, "description": "252d annualized rolling Sharpe ratio"},
    {"name": "rolling_sortino_60d", "category": "risk", "warmup": 40, "description": "60d annualized rolling Sortino ratio"},
    {"name": "downside_volatility_60d", "category": "risk", "warmup": 40, "description": "60d annualized downside deviation"},
    # Benchmark Relative Strength (vs NIFTY 50)
    {"name": "excess_ret_5d", "category": "relative_strength", "warmup": 5, "description": "5d excess return over NIFTY 50"},
    {"name": "excess_ret_20d", "category": "relative_strength", "warmup": 20, "description": "20d excess return over NIFTY 50"},
    {"name": "excess_ret_60d", "category": "relative_strength", "warmup": 60, "description": "60d excess return over NIFTY 50"},
    {"name": "excess_ret_252d", "category": "relative_strength", "warmup": 252, "description": "252d excess return over NIFTY 50"},
    {"name": "relative_strength_20d", "category": "relative_strength", "warmup": 20, "description": "20d stock/NIFTY50 ratio change"},
    {"name": "relative_strength_60d", "category": "relative_strength", "warmup": 60, "description": "60d stock/NIFTY50 ratio change"},
    {"name": "relative_strength_252d", "category": "relative_strength", "warmup": 252, "description": "252d stock/NIFTY50 ratio change"},
    {"name": "rolling_beta_60d", "category": "relative_strength", "warmup": 40, "description": "60d rolling beta vs NIFTY 50"},
    {"name": "rolling_corr_60d", "category": "relative_strength", "warmup": 40, "description": "60d rolling correlation with NIFTY 50"},
    {"name": "rolling_alpha_60d", "category": "relative_strength", "warmup": 40, "description": "60d annualized Jensen alpha vs NIFTY 50"},
    # Cross-sectional same-day ranks (0-1) & market regime context
    {"name": "bench_ret_20d", "category": "market_regime", "warmup": 20, "description": "NIFTY 50 20-session return"},
    {"name": "bench_ret_60d", "category": "market_regime", "warmup": 60, "description": "NIFTY 50 60-session return"},
    {"name": "bench_ann_vol_20d", "category": "market_regime", "warmup": 20, "description": "NIFTY 50 20d annualized volatility"},
    {"name": "bench_price_to_sma_50", "category": "market_regime", "warmup": 50, "description": "NIFTY 50 price / SMA(50) - 1"},
    {"name": "bench_price_to_sma_200", "category": "market_regime", "warmup": 200, "description": "NIFTY 50 price / SMA(200) - 1"},
    {"name": "cs_rank_ret_20d", "category": "cross_sectional", "warmup": 20, "description": "Cross-sectional percentile rank of ret_20d on date t"},
    {"name": "cs_rank_ret_60d", "category": "cross_sectional", "warmup": 60, "description": "Cross-sectional percentile rank of ret_60d on date t"},
    {"name": "cs_rank_vol_20d", "category": "cross_sectional", "warmup": 20, "description": "Cross-sectional percentile rank of volatility_20d on date t"},
    {"name": "cs_rank_rsi_14", "category": "cross_sectional", "warmup": 14, "description": "Cross-sectional percentile rank of rsi_14 on date t"},
    {"name": "cs_rank_rs_60d", "category": "cross_sectional", "warmup": 60, "description": "Cross-sectional percentile rank of relative_strength_60d on date t"},
]

MODEL_FEATURE_COLUMNS: tuple[str, ...] = tuple(item["name"] for item in FEATURE_DICTIONARY)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic cyclical calendar encodings from trading date."""
    out = df.copy()
    dt = pd.to_datetime(out["date"])
    dow = dt.dt.dayofweek.astype(float)
    month = dt.dt.month.astype(float)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    out["month_sin"] = np.sin(2.0 * np.pi * (month - 1.0) / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * (month - 1.0) / 12.0)
    return out


def add_cross_sectional_features(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly same-day cross-sectional percentile ranks across symbols."""
    if panel_df.empty:
        return panel_df
    out = panel_df.copy()
    rank_pairs = [
        ("ret_20d", "cs_rank_ret_20d"),
        ("ret_60d", "cs_rank_ret_60d"),
        ("ann_volatility_20d", "cs_rank_vol_20d"),
        ("rsi_14", "cs_rank_rsi_14"),
        ("relative_strength_60d", "cs_rank_rs_60d"),
    ]
    for src_col, dst_col in rank_pairs:
        if src_col in out.columns:
            out[dst_col] = out.groupby("date")[src_col].rank(pct=True, method="average")
        else:
            out[dst_col] = np.nan
    return out


def verify_prefix_causality(
    raw_df: pd.DataFrame,
    benchmark_df: pd.DataFrame | None = None,
    cutoff_idx: int = -10,
) -> bool:
    """Assert that truncating future bars does not alter past feature values (zero look-ahead)."""
    if len(raw_df) <= abs(cutoff_idx) + 30:
        return True
    full_feat = compute_technical_indicators(raw_df)
    full_feat = compute_quantitative_features(full_feat, benchmark_df=benchmark_df)

    truncated_raw = raw_df.iloc[:cutoff_idx].copy()
    trunc_bench = (
        benchmark_df[benchmark_df["date"].isin(truncated_raw["date"])].copy()
        if benchmark_df is not None and not benchmark_df.empty
        else None
    )
    trunc_feat = compute_technical_indicators(truncated_raw)
    trunc_feat = compute_quantitative_features(trunc_feat, benchmark_df=trunc_bench)

    check_cols = [c for c in ("ret_20d", "sma_20", "rsi_14", "macd", "atr_14", "rolling_sharpe_60d") if c in trunc_feat.columns]
    for col in check_cols:
        s1 = full_feat[col].iloc[: len(trunc_feat)].to_numpy(dtype=float)
        s2 = trunc_feat[col].to_numpy(dtype=float)
        if not np.allclose(s1, s2, rtol=1e-7, atol=1e-9, equal_nan=True):
            return False
    return True


class FeatureEngine:
    """Builds, validates, and persists point-in-time Parquet feature tables."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.features_dir = config.resolve_path(config.paths.data_features)
        self.features_dir.mkdir(parents=True, exist_ok=True)
        self.risk_free_rate = config.ml.risk_free_rate_annual

    def build_symbol_features(
        self,
        ohlcv_df: pd.DataFrame,
        benchmark_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Compute all causal features for a single symbol without cross-sectional ranks."""
        if ohlcv_df is None or ohlcv_df.empty:
            return pd.DataFrame()
        tech = compute_technical_indicators(ohlcv_df)
        quant = compute_quantitative_features(
            tech,
            benchmark_df=benchmark_df,
            risk_free_rate_annual=self.risk_free_rate,
        )
        feat = add_calendar_features(quant)
        feat["feature_version"] = "v1.0"
        return feat

    def build_universe_features(
        self,
        symbol_frames: dict[str, pd.DataFrame],
        benchmark_df: pd.DataFrame | None = None,
        save_parquet: bool = True,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Build full feature panel across symbols, add same-day cross-sectional ranks, and save."""
        per_symbol: list[pd.DataFrame] = []
        causality_checks: dict[str, bool] = {}

        for sym, df in sorted(symbol_frames.items()):
            if df is None or df.empty or sym.startswith("^") or sym.startswith("IDX_"):
                continue
            feat_df = self.build_symbol_features(df, benchmark_df=benchmark_df)
            if feat_df.empty:
                continue
            causality_checks[sym] = verify_prefix_causality(df, benchmark_df=benchmark_df)
            per_symbol.append(feat_df)

        if not per_symbol:
            return pd.DataFrame(), {"symbols": 0, "rows": 0, "causality_all_passed": True}

        panel = pd.concat(per_symbol, ignore_index=True)
        panel = add_cross_sectional_features(panel)
        panel = panel.sort_values(["symbol", "date"]).reset_index(drop=True)

        missing_rates = {
            col: round(float(panel[col].isna().mean()), 4)
            for col in MODEL_FEATURE_COLUMNS
            if col in panel.columns
        }

        if save_parquet:
            per_sym_dir = self.features_dir / "by_symbol"
            per_sym_dir.mkdir(parents=True, exist_ok=True)
            for sym, grp in panel.groupby("symbol"):
                safe = str(sym).upper().replace("^", "IDX_")
                grp.to_parquet(per_sym_dir / f"{safe}.parquet", index=False)

            panel_path = self.features_dir / "features_panel.parquet"
            panel.to_parquet(panel_path, index=False)

            dict_path = self.features_dir / "feature_dictionary.json"
            dict_path.write_text(json.dumps(FEATURE_DICTIONARY, indent=2), encoding="utf-8")

        meta = {
            "symbols": int(panel["symbol"].nunique()),
            "rows": int(len(panel)),
            "min_date": str(panel["date"].min()),
            "max_date": str(panel["date"].max()),
            "feature_count": len(MODEL_FEATURE_COLUMNS),
            "causality_all_passed": all(causality_checks.values()),
            "missing_rates_sample": dict(list(missing_rates.items())[:15]),
        }
        return panel, meta
