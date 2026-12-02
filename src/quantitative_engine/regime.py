"""Market regime detection engine (rule-based + statistical GMM/clustering).

Classifies NIFTY 50 (or any market index/stock) into explicit, interpretable
trend, volatility, and risk-appetite regimes with human-readable explanations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


@dataclass
class MarketRegimeResult:
    """Explainable market regime classification output."""

    symbol: str
    as_of_date: str
    trend_regime: str  # "Bullish" | "Bearish" | "Sideways"
    volatility_regime: str  # "High Volatility" | "Normal Volatility" | "Low Volatility"
    risk_appetite: str  # "Risk-On" | "Neutral" | "Risk-Off"
    statistical_state: str
    regime_score: float  # 0-100 (higher = more constructive/risk-on)
    confidence: float
    explanation: list[str]
    metrics: dict[str, float | None]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_market_regime(
    index_df: pd.DataFrame,
    symbol: str = "^NSEI",
    breadth_adv_ratio: float | None = None,
) -> MarketRegimeResult:
    """Classify current market regime using rule-based + statistical GMM evidence."""
    if index_df is None or index_df.empty or len(index_df) < 30:
        return MarketRegimeResult(
            symbol=symbol,
            as_of_date="",
            trend_regime="Unknown",
            volatility_regime="Unknown",
            risk_appetite="Neutral",
            statistical_state="Unavailable",
            regime_score=50.0,
            confidence=0.0,
            explanation=["Insufficient index history (<30 trading sessions) for regime detection."],
            metrics={},
        )

    df = index_df.copy()
    df["_dt"] = pd.to_datetime(df["date"])
    df = df.sort_values("_dt").reset_index(drop=True)
    close = pd.to_numeric(df["adjusted_close"], errors="coerce")
    ret_1d = close.pct_change(1)
    ret_20d = close.pct_change(20)
    ret_60d = close.pct_change(60)
    sma_20 = close.rolling(20, min_periods=20).mean()
    sma_50 = close.rolling(50, min_periods=30).mean()
    sma_200 = close.rolling(200, min_periods=60).mean()
    vol_20d = ret_1d.rolling(20, min_periods=15).std() * np.sqrt(252.0)
    vol_252_med = vol_20d.rolling(252, min_periods=60).median()
    vol_252_p75 = vol_20d.rolling(252, min_periods=60).quantile(0.75)
    vol_252_p25 = vol_20d.rolling(252, min_periods=60).quantile(0.25)
    dd_60d = close / close.rolling(60, min_periods=20).max() - 1.0

    last_idx = len(df) - 1
    c_now = float(close.iloc[last_idx])
    s20 = float(sma_20.iloc[last_idx]) if pd.notna(sma_20.iloc[last_idx]) else c_now
    s50 = float(sma_50.iloc[last_idx]) if pd.notna(sma_50.iloc[last_idx]) else s20
    s200 = float(sma_200.iloc[last_idx]) if pd.notna(sma_200.iloc[last_idx]) else s50
    r20 = float(ret_20d.iloc[last_idx]) if pd.notna(ret_20d.iloc[last_idx]) else 0.0
    r60 = float(ret_60d.iloc[last_idx]) if pd.notna(ret_60d.iloc[last_idx]) else r20
    v20 = float(vol_20d.iloc[last_idx]) if pd.notna(vol_20d.iloc[last_idx]) else 0.15
    v_med = float(vol_252_med.iloc[last_idx]) if pd.notna(vol_252_med.iloc[last_idx]) else 0.15
    v_p75 = float(vol_252_p75.iloc[last_idx]) if pd.notna(vol_252_p75.iloc[last_idx]) else 0.20
    v_p25 = float(vol_252_p25.iloc[last_idx]) if pd.notna(vol_252_p25.iloc[last_idx]) else 0.11
    dd_now = float(dd_60d.iloc[last_idx]) if pd.notna(dd_60d.iloc[last_idx]) else 0.0

    explanation: list[str] = []

    # 1. Transparent rule-based trend classification
    trend_score = 0
    if c_now > s50:
        trend_score += 1
        explanation.append(f"Index ({c_now:,.1f}) is trading above 50-DMA ({s50:,.1f}).")
    else:
        trend_score -= 1
        explanation.append(f"Index ({c_now:,.1f}) is trading below 50-DMA ({s50:,.1f}).")

    if c_now > s200 and s50 >= s200:
        trend_score += 1
        explanation.append(f"50-DMA is above 200-DMA ({s200:,.1f}), confirming positive medium/long-term structure.")
    elif c_now < s200 and s50 < s200:
        trend_score -= 1
        explanation.append(f"Index and 50-DMA are below 200-DMA ({s200:,.1f}), indicating structural weakness.")

    if r60 > 0.04:
        trend_score += 1
    elif r60 < -0.04:
        trend_score -= 1

    if trend_score >= 2:
        trend_regime = "Bullish"
    elif trend_score <= -2:
        trend_regime = "Bearish"
    else:
        trend_regime = "Sideways"
    explanation.append(f"20-session return is {r20:+.2%} and 60-session return is {r60:+.2%} -> Trend: {trend_regime}.")

    # 2. Volatility regime
    if v20 >= max(v_p75, 0.20):
        volatility_regime = "High Volatility"
        explanation.append(f"20d annualized volatility ({v20:.1%}) exceeds 75th percentile ({v_p75:.1%}).")
    elif v20 <= min(v_p25, 0.12):
        volatility_regime = "Low Volatility"
        explanation.append(f"20d annualized volatility ({v20:.1%}) is below 25th percentile ({v_p25:.1%}).")
    else:
        volatility_regime = "Normal Volatility"
        explanation.append(f"20d annualized volatility ({v20:.1%}) is near its 1-year median ({v_med:.1%}).")

    # 3. Statistical GMM regime verification (strictly fit on past data <= today)
    statistical_state = "Not Fit (<120 bars)"
    gmm_conf = 0.55
    state_df = pd.DataFrame({"r20": ret_20d, "v20": vol_20d, "dd60": dd_60d}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(state_df) >= 120 and (state_df.std() > 1e-9).all():
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(state_df.values)
        gmm = GaussianMixture(n_components=3, covariance_type="diag", random_state=42, n_init=3)
        labels = gmm.fit_predict(x_scaled)
        probs = gmm.predict_proba(x_scaled)
        # Rank clusters by mean r20 so state labels are deterministic
        cluster_means = {
            c: float(state_df["r20"].iloc[labels == c].mean()) for c in range(3) if (labels == c).any()
        }
        ordered = [k for k, _ in sorted(cluster_means.items(), key=lambda kv: kv[1])]
        name_map = {}
        if len(ordered) == 3:
            name_map = {ordered[0]: "Bear/Stress Cluster", ordered[1]: "Range/Transition Cluster", ordered[2]: "Bull/Expansion Cluster"}
        current_label = int(labels[-1])
        statistical_state = name_map.get(current_label, f"Cluster {current_label}")
        gmm_conf = float(np.max(probs[-1]))
        explanation.append(f"Statistical 3-state GMM assigns '{statistical_state}' (posterior={gmm_conf:.0%}).")

    # 4. Risk-On / Risk-Off composite score (0-100)
    score = 50.0 + trend_score * 12.0
    if volatility_regime == "High Volatility":
        score -= 15.0
    elif volatility_regime == "Low Volatility":
        score += 5.0
    if dd_now < -0.08:
        score -= 10.0
    if breadth_adv_ratio is not None:
        score += (breadth_adv_ratio - 0.5) * 20.0
        explanation.append(f"Universe breadth advancers ratio is {breadth_adv_ratio:.1%}.")

    score = float(np.clip(score, 5.0, 95.0))
    if score >= 62.0 and volatility_regime != "High Volatility":
        risk_appetite = "Risk-On"
    elif score <= 40.0 or (trend_regime == "Bearish" and volatility_regime == "High Volatility"):
        risk_appetite = "Risk-Off"
    else:
        risk_appetite = "Neutral"

    return MarketRegimeResult(
        symbol=symbol,
        as_of_date=str(df["date"].iloc[last_idx]),
        trend_regime=trend_regime,
        volatility_regime=volatility_regime,
        risk_appetite=risk_appetite,
        statistical_state=statistical_state,
        regime_score=round(score, 2),
        confidence=round(gmm_conf, 3),
        explanation=explanation,
        metrics={
            "close": round(c_now, 2),
            "sma_20": round(s20, 2),
            "sma_50": round(s50, 2),
            "sma_200": round(s200, 2),
            "ret_20d": round(r20, 4),
            "ret_60d": round(r60, 4),
            "ann_vol_20d": round(v20, 4),
            "drawdown_60d": round(dd_now, 4),
            "breadth_adv_ratio": round(breadth_adv_ratio, 4) if breadth_adv_ratio is not None else None,
        },
    )
