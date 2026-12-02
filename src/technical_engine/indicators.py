"""Strictly causal technical analysis indicators for Indian equities.

All indicators operate on adjusted OHLC prices (Open/High/Low scaled by the same
corporate-action adjustment_factor as adjusted_close) so splits and bonuses never
create artificial technical signals, while unadjusted_close remains untouched.
No future observations or backward filling are ever used.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    den_clean = den.replace(0.0, np.nan)
    return num / den_clean


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder-smoothed Relative Strength Index (0-100)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss == 0 and avg_gain > 0, RSI is 100; when both 0, 50
    both_zero = (avg_gain == 0) & (avg_loss == 0)
    only_loss_zero = (avg_loss == 0) & (avg_gain > 0)
    rsi = rsi.where(~only_loss_zero, 100.0).where(~both_zero, 50.0)
    return rsi


def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range using Wilder smoothing."""
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def compute_adx(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute ADX, +DI, and -DI."""
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr = compute_atr(high, low, close, period=period)
    plus_dm_s = pd.Series(plus_dm, index=high.index).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    minus_dm_s = pd.Series(minus_dm, index=high.index).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    plus_di = 100.0 * _safe_div(plus_dm_s, atr)
    minus_di = 100.0 * _safe_div(minus_dm_s, atr)
    dx = 100.0 * _safe_div((plus_di - minus_di).abs(), plus_di + minus_di)
    adx = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return adx, plus_di, minus_di


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute full set of causal technical indicators for a single symbol DataFrame.

    Expects columns: date, open, high, low, unadjusted_close (or close),
    adjusted_close, volume. Preserves row order sorted chronologically by date.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    out["_sort_dt"] = pd.to_datetime(out["date"])
    out = out.sort_values("_sort_dt").reset_index(drop=True)

    raw_close = pd.to_numeric(
        out["unadjusted_close"] if "unadjusted_close" in out.columns else out["close"],
        errors="coerce",
    )
    adj_close = pd.to_numeric(
        out["adjusted_close"] if "adjusted_close" in out.columns else raw_close,
        errors="coerce",
    )
    scale = _safe_div(adj_close, raw_close).fillna(1.0)
    open_adj = pd.to_numeric(out["open"], errors="coerce") * scale
    high_adj = pd.to_numeric(out["high"], errors="coerce") * scale
    low_adj = pd.to_numeric(out["low"], errors="coerce") * scale
    volume = pd.to_numeric(out["volume"], errors="coerce")

    out["adj_open"] = open_adj
    out["adj_high"] = high_adj
    out["adj_low"] = low_adj

    # Returns
    for w in (1, 5, 10, 20, 60, 120, 252):
        out[f"ret_{w}d"] = adj_close.pct_change(w)
    out["log_ret_1d"] = np.log(_safe_div(adj_close, adj_close.shift(1)))

    # Moving averages (SMA & EMA)
    for w in (10, 20, 50, 100, 200):
        sma = adj_close.rolling(w, min_periods=w).mean()
        out[f"sma_{w}"] = sma
        out[f"price_to_sma_{w}"] = _safe_div(adj_close, sma) - 1.0

    for w in (12, 26, 50):
        ema = adj_close.ewm(span=w, min_periods=w, adjust=False).mean()
        out[f"ema_{w}"] = ema
        out[f"price_to_ema_{w}"] = _safe_div(adj_close, ema) - 1.0

    # Crossovers and trend direction
    out["sma_20_50_cross"] = _safe_div(out["sma_20"] - out["sma_50"], out["sma_50"])
    out["sma_50_200_cross"] = _safe_div(out["sma_50"] - out["sma_200"], out["sma_200"])
    out["ema_12_26_cross"] = _safe_div(out["ema_12"] - out["ema_26"], out["ema_26"])
    out["sma_20_slope_5d"] = out["sma_20"].pct_change(5)
    out["sma_50_slope_10d"] = out["sma_50"].pct_change(10)
    out["trend_direction"] = np.where(
        out["sma_50"].notna() & out["sma_200"].notna(),
        np.where((adj_close > out["sma_50"]) & (out["sma_50"] > out["sma_200"]), 1,
                 np.where((adj_close < out["sma_50"]) & (out["sma_50"] < out["sma_200"]), -1, 0)),
        np.where(adj_close > out["sma_20"], 1, np.where(adj_close < out["sma_20"], -1, 0)),
    )

    # Momentum indicators
    out["rsi_14"] = compute_rsi(adj_close, period=14)
    out["macd"] = out["ema_12"] - out["ema_26"]
    out["macd_signal"] = out["macd"].ewm(span=9, min_periods=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]
    out["macd_hist_norm"] = _safe_div(out["macd_hist"], adj_close)

    for w in (5, 10, 20, 60):
        out[f"roc_{w}"] = adj_close.pct_change(w) * 100.0

    # Momentum composite score (mean of normalized ROCs)
    out["momentum_score_raw"] = (
        0.2 * out["roc_10"].fillna(0.0)
        + 0.4 * out["roc_20"].fillna(0.0)
        + 0.4 * out["roc_60"].fillna(0.0)
    )

    # Volatility & Bollinger Bands
    for w in (10, 20, 60):
        vol = out["log_ret_1d"].rolling(w, min_periods=w).std()
        out[f"volatility_{w}d"] = vol
        out[f"ann_volatility_{w}d"] = vol * np.sqrt(252.0)

    out["atr_14"] = compute_atr(high_adj, low_adj, adj_close, period=14)
    out["atr_pct_14"] = _safe_div(out["atr_14"], adj_close)

    bb_mid = adj_close.rolling(20, min_periods=20).mean()
    bb_std = adj_close.rolling(20, min_periods=20).std()
    out["bb_mid"] = bb_mid
    out["bb_upper"] = bb_mid + 2.0 * bb_std
    out["bb_lower"] = bb_mid - 2.0 * bb_std
    out["bb_bandwidth"] = _safe_div(out["bb_upper"] - out["bb_lower"], bb_mid)
    out["bb_pct_b"] = _safe_div(adj_close - out["bb_lower"], out["bb_upper"] - out["bb_lower"])

    # ADX & Stochastic
    adx, plus_di, minus_di = compute_adx(high_adj, low_adj, adj_close, period=14)
    out["adx_14"] = adx
    out["plus_di_14"] = plus_di
    out["minus_di_14"] = minus_di

    low_14 = low_adj.rolling(14, min_periods=14).min()
    high_14 = high_adj.rolling(14, min_periods=14).max()
    out["stoch_k_14"] = 100.0 * _safe_div(adj_close - low_14, high_14 - low_14)
    out["stoch_d_3"] = out["stoch_k_14"].rolling(3, min_periods=3).mean()

    # Volume indicators
    out["volume_sma_20"] = volume.rolling(20, min_periods=20).mean()
    out["volume_sma_50"] = volume.rolling(50, min_periods=50).mean()
    out["relative_volume_20"] = _safe_div(volume, out["volume_sma_20"])
    out["volume_change_1d"] = volume.pct_change(1)
    out["volume_change_5d"] = _safe_div(volume.rolling(5, min_periods=5).mean(), out["volume_sma_20"]) - 1.0

    direction = np.sign(adj_close.diff().fillna(0.0))
    obv = (direction * volume.fillna(0.0)).cumsum()
    out["obv"] = obv.where(volume.notna(), np.nan)
    out["obv_sma_20"] = out["obv"].rolling(20, min_periods=20).mean()
    out["obv_trend"] = _safe_div(out["obv"] - out["obv_sma_20"], out["obv_sma_20"].abs() + 1e-9)

    # Price-volume trend & intraday range
    out["intraday_range_pct"] = _safe_div(high_adj - low_adj, adj_close)
    out["close_location_value"] = _safe_div((adj_close - low_adj) - (high_adj - adj_close), high_adj - low_adj)
    out["price_volume_corr_20"] = adj_close.pct_change(1).rolling(20, min_periods=20).corr(volume)

    # Support, resistance & breakouts (strictly causal: prior N bars excluding today for breakout check)
    out["resistance_20d"] = high_adj.rolling(20, min_periods=20).max()
    out["support_20d"] = low_adj.rolling(20, min_periods=20).min()
    out["resistance_60d"] = high_adj.rolling(60, min_periods=60).max()
    out["support_60d"] = low_adj.rolling(60, min_periods=60).min()
    out["dist_to_52w_high"] = _safe_div(adj_close, high_adj.rolling(252, min_periods=60).max()) - 1.0
    out["dist_to_52w_low"] = _safe_div(adj_close, low_adj.rolling(252, min_periods=60).min()) - 1.0

    prior_high_20 = high_adj.shift(1).rolling(20, min_periods=20).max()
    prior_low_20 = low_adj.shift(1).rolling(20, min_periods=20).min()
    out["price_breakout_20d_up"] = (adj_close > prior_high_20).astype("Int64")
    out["price_breakout_20d_down"] = (adj_close < prior_low_20).astype("Int64")
    out["volume_breakout"] = (out["relative_volume_20"] >= 1.8).astype("Int64")

    # Candlestick patterns (deterministic single & two-bar patterns)
    body = (adj_close - open_adj).abs()
    candle_range = (high_adj - low_adj).replace(0.0, np.nan)
    upper_wick = high_adj - np.maximum(open_adj, adj_close)
    lower_wick = np.minimum(open_adj, adj_close) - low_adj
    is_bull = adj_close > open_adj
    is_bear = adj_close < open_adj
    prev_open = open_adj.shift(1)
    prev_close = adj_close.shift(1)

    out["pattern_doji"] = (_safe_div(body, candle_range) <= 0.12).fillna(False)
    out["pattern_hammer"] = (
        (lower_wick >= 2.0 * body) & (upper_wick <= 0.5 * body) & (body > 0)
    ).fillna(False)
    out["pattern_shooting_star"] = (
        (upper_wick >= 2.0 * body) & (lower_wick <= 0.5 * body) & (body > 0)
    ).fillna(False)
    out["pattern_bullish_engulfing"] = (
        is_bull
        & (prev_close < prev_open)
        & (open_adj <= prev_close)
        & (adj_close >= prev_open)
    ).fillna(False)
    out["pattern_bearish_engulfing"] = (
        is_bear
        & (prev_close > prev_open)
        & (open_adj >= prev_close)
        & (adj_close <= prev_open)
    ).fillna(False)

    out = out.drop(columns=["_sort_dt"])
    return out


def summarize_technical_signals(tech_df: pd.DataFrame) -> dict[str, Any]:
    """Produce structured latest technical analysis summary & 0-100 technical score."""
    if tech_df is None or tech_df.empty:
        return {"available": False, "technical_score": None, "signals": []}

    latest = tech_df.iloc[-1]
    signals: list[dict[str, str]] = []
    score_parts: list[float] = []

    def _val(col: str) -> float | None:
        v = latest.get(col)
        if v is None or pd.isna(v):
            return None
        return float(v)

    # Trend score (0-100)
    trend_pts = 50.0
    p_sma50 = _val("price_to_sma_50")
    p_sma200 = _val("price_to_sma_200")
    sma_50_200 = _val("sma_50_200_cross")
    if p_sma50 is not None:
        trend_pts += 20.0 if p_sma50 > 0 else -20.0
        signals.append({
            "indicator": "Price vs SMA 50",
            "status": "bullish" if p_sma50 > 0 else "bearish",
            "detail": f"{p_sma50:+.2%} vs SMA 50",
        })
    if p_sma200 is not None:
        trend_pts += 20.0 if p_sma200 > 0 else -20.0
        signals.append({
            "indicator": "Price vs SMA 200",
            "status": "bullish" if p_sma200 > 0 else "bearish",
            "detail": f"{p_sma200:+.2%} vs SMA 200",
        })
    if sma_50_200 is not None:
        trend_pts += 10.0 if sma_50_200 > 0 else -10.0
    score_parts.append(float(np.clip(trend_pts, 0.0, 100.0)))

    # RSI & Momentum score
    rsi = _val("rsi_14")
    macd_hist = _val("macd_hist")
    mom_pts = 50.0
    if rsi is not None:
        if 50 <= rsi <= 70:
            mom_pts += 25.0
            rsi_status = "bullish"
        elif rsi > 70:
            mom_pts += 10.0
            rsi_status = "overbought"
        elif 30 <= rsi < 50:
            mom_pts -= 15.0
            rsi_status = "weak"
        else:
            mom_pts -= 10.0
            rsi_status = "oversold"
        signals.append({"indicator": "RSI (14)", "status": rsi_status, "detail": f"RSI={rsi:.1f}"})
    if macd_hist is not None:
        mom_pts += 20.0 if macd_hist > 0 else -20.0
        signals.append({
            "indicator": "MACD Histogram",
            "status": "bullish" if macd_hist > 0 else "bearish",
            "detail": f"Hist={macd_hist:+.3f}",
        })
    score_parts.append(float(np.clip(mom_pts, 0.0, 100.0)))

    # Volume & Breakout score
    rel_vol = _val("relative_volume_20")
    obv_trend = _val("obv_trend")
    vol_pts = 50.0
    if rel_vol is not None:
        if rel_vol >= 1.5 and (_val("ret_1d") or 0.0) > 0:
            vol_pts += 25.0
        elif rel_vol >= 1.5 and (_val("ret_1d") or 0.0) < 0:
            vol_pts -= 20.0
        signals.append({"indicator": "Relative Volume (20d)", "status": "neutral", "detail": f"{rel_vol:.2f}x"})
    if obv_trend is not None:
        vol_pts += 15.0 if obv_trend > 0 else -15.0
    if latest.get("price_breakout_20d_up") == 1:
        vol_pts += 15.0
        signals.append({"indicator": "20d Breakout", "status": "bullish", "detail": "Closed above 20d high"})
    elif latest.get("price_breakout_20d_down") == 1:
        vol_pts -= 15.0
        signals.append({"indicator": "20d Breakdown", "status": "bearish", "detail": "Closed below 20d low"})
    score_parts.append(float(np.clip(vol_pts, 0.0, 100.0)))

    patterns = [
        name.replace("pattern_", "").replace("_", " ").title()
        for name in (
            "pattern_doji",
            "pattern_hammer",
            "pattern_shooting_star",
            "pattern_bullish_engulfing",
            "pattern_bearish_engulfing",
        )
        if bool(latest.get(name, False))
    ]

    return {
        "available": True,
        "date": str(latest.get("date")),
        "adjusted_close": _val("adjusted_close"),
        "unadjusted_close": _val("unadjusted_close"),
        "technical_score": round(float(np.mean(score_parts)), 2) if score_parts else None,
        "trend_direction": int(latest.get("trend_direction", 0)) if pd.notna(latest.get("trend_direction")) else 0,
        "rsi_14": rsi,
        "macd": _val("macd"),
        "macd_signal": _val("macd_signal"),
        "macd_hist": macd_hist,
        "adx_14": _val("adx_14"),
        "stoch_k_14": _val("stoch_k_14"),
        "atr_14": _val("atr_14"),
        "atr_pct_14": _val("atr_pct_14"),
        "bb_upper": _val("bb_upper"),
        "bb_mid": _val("bb_mid"),
        "bb_lower": _val("bb_lower"),
        "bb_pct_b": _val("bb_pct_b"),
        "sma_20": _val("sma_20"),
        "sma_50": _val("sma_50"),
        "sma_200": _val("sma_200"),
        "ema_12": _val("ema_12"),
        "ema_26": _val("ema_26"),
        "support_20d": _val("support_20d"),
        "resistance_20d": _val("resistance_20d"),
        "support_60d": _val("support_60d"),
        "resistance_60d": _val("resistance_60d"),
        "relative_volume_20": rel_vol,
        "candlestick_patterns": patterns,
        "signals": signals,
    }
