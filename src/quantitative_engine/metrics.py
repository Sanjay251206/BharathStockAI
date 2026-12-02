"""Quantitative research and benchmark-relative risk metrics.

All rolling statistics and benchmark comparisons align stock and NIFTY 50
observations strictly by trading date with zero look-ahead or backward filling.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252.0


def _safe_div(num: pd.Series | float, den: pd.Series | float) -> pd.Series | float:
    if isinstance(den, pd.Series):
        return num / den.replace(0.0, np.nan)
    return np.nan if den == 0 or pd.isna(den) else num / den


def compute_quantitative_features(
    stock_df: pd.DataFrame,
    benchmark_df: pd.DataFrame | None = None,
    risk_free_rate_annual: float = 0.065,
) -> pd.DataFrame:
    """Compute causal rolling risk, liquidity, and NIFTY 50 relative-strength features."""
    if stock_df is None or stock_df.empty:
        return pd.DataFrame()

    out = stock_df.copy()
    out["_sort_dt"] = pd.to_datetime(out["date"])
    out = out.sort_values("_sort_dt").reset_index(drop=True)

    adj_close = pd.to_numeric(
        out["adjusted_close"] if "adjusted_close" in out.columns else out["unadjusted_close"],
        errors="coerce",
    )
    daily_ret = adj_close.pct_change(1)
    daily_rf = (1.0 + risk_free_rate_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0

    # Rolling & cumulative drawdown
    running_max = adj_close.cummax()
    out["drawdown_cum"] = _safe_div(adj_close, running_max) - 1.0
    for w in (20, 60, 252):
        roll_max = adj_close.rolling(w, min_periods=min(20, w)).max()
        out[f"rolling_drawdown_{w}d"] = _safe_div(adj_close, roll_max) - 1.0
        out[f"max_drawdown_{w}d"] = out[f"rolling_drawdown_{w}d"].rolling(w, min_periods=min(20, w)).min()

    # Rolling Sharpe, Sortino, and downside volatility (60d and 252d)
    for w in (60, 252):
        min_p = min(40, w)
        excess_daily = daily_ret - daily_rf
        mean_ex = excess_daily.rolling(w, min_periods=min_p).mean()
        std_tot = daily_ret.rolling(w, min_periods=min_p).std()
        out[f"rolling_sharpe_{w}d"] = _safe_div(mean_ex, std_tot) * np.sqrt(TRADING_DAYS_PER_YEAR)

        downside_sq = np.square(np.minimum(excess_daily, 0.0))
        downside_dev = np.sqrt(downside_sq.rolling(w, min_periods=min_p).mean())
        out[f"downside_volatility_{w}d"] = downside_dev * np.sqrt(TRADING_DAYS_PER_YEAR)
        out[f"rolling_sortino_{w}d"] = _safe_div(mean_ex, downside_dev) * np.sqrt(TRADING_DAYS_PER_YEAR)

    # Liquidity metrics (INR turnover proxy = unadjusted_close * volume when turnover missing)
    raw_close = pd.to_numeric(
        out["unadjusted_close"] if "unadjusted_close" in out.columns else adj_close,
        errors="coerce",
    )
    volume = pd.to_numeric(out["volume"], errors="coerce")
    dollar_vol = (
        pd.to_numeric(out["turnover"], errors="coerce").fillna(raw_close * volume)
        if "turnover" in out.columns
        else (raw_close * volume)
    )
    out["dollar_volume"] = dollar_vol
    out["adv_20d_inr"] = dollar_vol.rolling(20, min_periods=10).mean()
    out["adv_60d_inr"] = dollar_vol.rolling(60, min_periods=20).mean()
    # Amihud illiquidity ratio (scaled by 1e6 for readability)
    out["amihud_illiquidity_20d"] = (
        (daily_ret.abs() / (dollar_vol / 1e6).replace(0.0, np.nan))
        .rolling(20, min_periods=10)
        .mean()
    )

    # Benchmark alignment & relative strength vs NIFTY 50
    if benchmark_df is not None and not benchmark_df.empty:
        bench = benchmark_df[["date", "adjusted_close"]].copy()
        bench = bench.rename(columns={"adjusted_close": "bench_close"})
        bench["bench_close"] = pd.to_numeric(bench["bench_close"], errors="coerce")
        bench["bench_date"] = pd.to_datetime(bench["date"])
        bench = bench.sort_values("bench_date").drop_duplicates(subset=["date"]).reset_index(drop=True)
        bench["bench_ret_1d"] = bench["bench_close"].pct_change(1, fill_method=None)
        bench["bench_ann_vol_20d"] = bench["bench_ret_1d"].rolling(20, min_periods=15).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        bench["bench_price_to_sma_50"] = _safe_div(bench["bench_close"], bench["bench_close"].rolling(50, min_periods=30).mean()) - 1.0
        bench["bench_price_to_sma_200"] = _safe_div(bench["bench_close"], bench["bench_close"].rolling(200, min_periods=60).mean()) - 1.0
        for w in (5, 20, 60, 120, 252):
            bench[f"bench_ret_{w}d"] = bench["bench_close"].pct_change(w, fill_method=None)

        merged = out.merge(
            bench[
                [
                    "date",
                    "bench_close",
                    "bench_ret_1d",
                    "bench_ret_5d",
                    "bench_ret_20d",
                    "bench_ret_60d",
                    "bench_ret_120d",
                    "bench_ret_252d",
                    "bench_ann_vol_20d",
                    "bench_price_to_sma_50",
                    "bench_price_to_sma_200",
                ]
            ],
            on="date",
            how="left",
        )
        out["bench_ret_1d"] = merged["bench_ret_1d"]
        out["bench_ret_20d"] = merged["bench_ret_20d"]
        out["bench_ret_60d"] = merged["bench_ret_60d"]
        out["bench_ann_vol_20d"] = merged["bench_ann_vol_20d"]
        out["bench_price_to_sma_50"] = merged["bench_price_to_sma_50"]
        out["bench_price_to_sma_200"] = merged["bench_price_to_sma_200"]
        out["excess_ret_1d"] = daily_ret - merged["bench_ret_1d"]
        for w in (5, 20, 60, 120, 252):
            stock_w = adj_close.pct_change(w, fill_method=None)
            out[f"excess_ret_{w}d"] = stock_w - merged[f"bench_ret_{w}d"]

        # Relative strength ratio (normalized so 20d/60d/252d changes are scale-free)
        rel_ratio = _safe_div(adj_close, merged["bench_close"])
        out["relative_strength_20d"] = rel_ratio.pct_change(20, fill_method=None)
        out["relative_strength_60d"] = rel_ratio.pct_change(60, fill_method=None)
        out["relative_strength_252d"] = rel_ratio.pct_change(252, fill_method=None)

        for w in (60, 120, 252):
            min_p = min(40, w)
            cov = daily_ret.rolling(w, min_periods=min_p).cov(merged["bench_ret_1d"])
            var_b = merged["bench_ret_1d"].rolling(w, min_periods=min_p).var()
            beta = _safe_div(cov, var_b)
            out[f"rolling_beta_{w}d"] = beta
            out[f"rolling_corr_{w}d"] = daily_ret.rolling(w, min_periods=min_p).corr(merged["bench_ret_1d"])
            # Annualized Jensen's alpha over rolling window
            stock_ann = (daily_ret.rolling(w, min_periods=min_p).mean() - daily_rf) * TRADING_DAYS_PER_YEAR
            bench_ann = (merged["bench_ret_1d"].rolling(w, min_periods=min_p).mean() - daily_rf) * TRADING_DAYS_PER_YEAR
            out[f"rolling_alpha_{w}d"] = stock_ann - beta * bench_ann
    else:
        for col in (
            "bench_ret_1d",
            "bench_ret_20d",
            "bench_ret_60d",
            "bench_ann_vol_20d",
            "bench_price_to_sma_50",
            "bench_price_to_sma_200",
            "excess_ret_1d",
            "excess_ret_5d",
            "excess_ret_20d",
            "excess_ret_60d",
            "excess_ret_120d",
            "excess_ret_252d",
            "relative_strength_20d",
            "relative_strength_60d",
            "relative_strength_252d",
            "rolling_beta_60d",
            "rolling_corr_60d",
            "rolling_alpha_60d",
            "rolling_beta_120d",
            "rolling_corr_120d",
            "rolling_alpha_120d",
            "rolling_beta_252d",
            "rolling_corr_252d",
            "rolling_alpha_252d",
        ):
            out[col] = np.nan

    out = out.drop(columns=["_sort_dt"])
    return out


def summarize_quantitative_metrics(
    quant_df: pd.DataFrame,
    risk_free_rate_annual: float = 0.065,
) -> dict[str, Any]:
    """Compute point-in-time full-sample & rolling quantitative summary + 0-100 score."""
    if quant_df is None or quant_df.empty:
        return {"available": False, "quantitative_score": None}

    df = quant_df.copy()
    adj_close = pd.to_numeric(df["adjusted_close"], errors="coerce").dropna()
    if len(adj_close) < 20:
        return {"available": False, "quantitative_score": None}

    rets = adj_close.pct_change().dropna()
    n_days = len(rets)
    total_return = float(adj_close.iloc[-1] / adj_close.iloc[0] - 1.0)
    years = max(n_days / TRADING_DAYS_PER_YEAR, 1e-6)
    cagr = float((adj_close.iloc[-1] / adj_close.iloc[0]) ** (1.0 / years) - 1.0)
    ann_vol = float(rets.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
    daily_rf = (1.0 + risk_free_rate_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess_rets = rets - daily_rf
    sharpe = float((excess_rets.mean() / rets.std()) * np.sqrt(TRADING_DAYS_PER_YEAR)) if rets.std() > 0 else 0.0

    downside = np.sqrt(np.mean(np.square(np.minimum(excess_rets, 0.0))))
    sortino = float((excess_rets.mean() / downside) * np.sqrt(TRADING_DAYS_PER_YEAR)) if downside > 0 else 0.0

    cum_max = adj_close.cummax()
    dd = adj_close / cum_max - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    var_95 = float(np.percentile(rets, 5))
    var_99 = float(np.percentile(rets, 1))
    cvar_95 = float(rets[rets <= var_95].mean()) if (rets <= var_95).any() else var_95
    cvar_99 = float(rets[rets <= var_99].mean()) if (rets <= var_99).any() else var_99

    latest = df.iloc[-1]

    def _f(col: str) -> float | None:
        v = latest.get(col)
        return None if v is None or pd.isna(v) else float(v)

    # Quantitative composite score (0-100)
    score = 50.0
    score += float(np.clip(sharpe * 15.0, -20.0, 20.0))
    rs60 = _f("relative_strength_60d")
    if rs60 is not None:
        score += float(np.clip(rs60 * 100.0, -15.0, 15.0))
    alpha252 = _f("rolling_alpha_252d")
    if alpha252 is not None:
        score += float(np.clip(alpha252 * 40.0, -10.0, 10.0))
    if max_dd < -0.35:
        score -= 10.0
    elif max_dd > -0.15:
        score += 5.0

    return {
        "available": True,
        "date": str(latest.get("date")),
        "observations": int(n_days),
        "total_return": round(total_return, 4),
        "cagr": round(cagr, 4),
        "ann_volatility": round(ann_vol, 4),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "max_drawdown": round(max_dd, 4),
        "calmar_ratio": round(calmar, 3),
        "var_95_daily": round(var_95, 4),
        "var_99_daily": round(var_99, 4),
        "cvar_95_daily": round(cvar_95, 4),
        "cvar_99_daily": round(cvar_99, 4),
        "beta_60d": _f("rolling_beta_60d"),
        "beta_252d": _f("rolling_beta_252d"),
        "alpha_252d": _f("rolling_alpha_252d"),
        "correlation_60d": _f("rolling_corr_60d"),
        "relative_strength_20d": _f("relative_strength_20d"),
        "relative_strength_60d": rs60,
        "relative_strength_252d": _f("relative_strength_252d"),
        "adv_20d_inr": _f("adv_20d_inr"),
        "amihud_illiquidity_20d": _f("amihud_illiquidity_20d"),
        "quantitative_score": round(float(np.clip(score, 0.0, 100.0)), 2),
    }
