"""Explainable AI Stock Scoring & Recommendation Engine (Phase 7).

Combines Fundamental, Technical, Quantitative, ML Prediction, Sentiment,
and Market Regime / Risk evidence using configurable weights.

Strict rules:
- Missing inputs are NEVER scored as positive evidence.
- Mandatory data-quality or risk gate failures block BUY CANDIDATE.
- Never invents target prices or guaranteed returns; Bull/Base/Bear cases
  are explicitly labeled statistical scenarios based on historical/model ranges.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.utils.config import AppConfig, RecommendationWeights


class RecommendationEngine:
    """Computes transparent multi-factor research scores and classifications."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def evaluate_stock(
        self,
        symbol: str,
        company_name: str,
        as_of_date: str,
        current_price: float,
        adjusted_close: float,
        data_quality_passed: bool,
        is_stale: bool,
        fundamental: dict[str, Any] | None = None,
        technical: dict[str, Any] | None = None,
        quantitative: dict[str, Any] | None = None,
        ml_prediction: dict[str, Any] | None = None,
        sentiment: dict[str, Any] | None = None,
        regime: dict[str, Any] | None = None,
        weights_override: RecommendationWeights | None = None,
    ) -> dict[str, Any]:
        """Produce a complete, explainable stock research recommendation."""
        w = weights_override or self.config.recommendation_weights

        fund_score = (fundamental or {}).get("scores", {}).get("fundamental_score")
        tech_score = (technical or {}).get("technical_score")
        quant_score = (quantitative or {}).get("quantitative_score")
        sent_score = (sentiment or {}).get("sentiment_score_0_100")

        # ML evidence score (0-100) derived strictly from calibrated probability + outperformance
        ml_score: float | None = None
        if ml_prediction and ml_prediction.get("available"):
            p_pos = ml_prediction.get("prob_positive_return", 0.5)
            p_out = ml_prediction.get("prob_outperform_nifty50")
            base_prob = 0.65 * p_pos + 0.35 * (p_out if p_out is not None else p_pos)
            ml_score = round(float(np.clip(50.0 + (base_prob - 0.5) * 140.0, 5.0, 95.0)), 2)

        # Regime & Risk context score (0-100)
        ann_vol = (quantitative or {}).get("ann_volatility")
        max_dd = (quantitative or {}).get("max_drawdown")
        regime_score = (regime or {}).get("regime_score")
        risk_parts: list[float] = []
        if regime_score is not None:
            risk_parts.append(float(regime_score))
        if ann_vol is not None:
            # Lower volatility -> higher stability score
            risk_parts.append(float(np.clip(90.0 - ann_vol * 130.0, 10.0, 90.0)))
        if max_dd is not None:
            risk_parts.append(float(np.clip(90.0 + max_dd * 120.0, 10.0, 90.0)))
        regime_risk_score = round(float(np.mean(risk_parts)), 2) if risk_parts else None

        # Aggregate ONLY over available evidence pillars (missing inputs are never scored positive)
        component_map = {
            "fundamental": (fund_score, w.fundamental),
            "technical": (tech_score, w.technical),
            "quantitative": (quant_score, w.quantitative),
            "ml": (ml_score, w.ml),
            "sentiment": (sent_score, w.sentiment),
            "regime_risk": (regime_risk_score, w.regime_risk),
        }
        active_weight = sum(wt for val, wt in component_map.values() if val is not None)
        if active_weight > 0:
            overall_score = round(
                sum(float(val) * wt for val, wt in component_map.values() if val is not None) / active_weight,
                2,
            )
        else:
            overall_score = 0.0

        evidence_coverage = round(100.0 * active_weight / max(
            w.fundamental + w.technical + w.quantitative + w.ml + w.sentiment + w.regime_risk, 1e-6
        ), 1)

        # Risk classification
        risk_flags: list[str] = []
        if ann_vol is not None and ann_vol > 0.38:
            risk_flags.append(f"High annualized volatility ({ann_vol:.1%})")
        if max_dd is not None and max_dd < -0.35:
            risk_flags.append(f"Deep historical drawdown ({max_dd:.1%})")
        adv = (quantitative or {}).get("adv_20d_inr")
        if adv is not None and adv < 5_000_000:  # < INR 50 lakh daily turnover
            risk_flags.append(f"Thin liquidity (20d ADV INR {adv:,.0f})")
        d_to_e = (fundamental or {}).get("financial_health", {}).get("debt_to_equity")
        if d_to_e is not None and d_to_e > 2.0:
            risk_flags.append(f"Elevated leverage (Debt/Equity {d_to_e:.2f}x)")

        if len(risk_flags) >= 2 or (ann_vol and ann_vol > 0.45):
            risk_level = "High"
        elif len(risk_flags) == 1 or (ann_vol and ann_vol > 0.28):
            risk_level = "Elevated"
        elif ann_vol and ann_vol < 0.20 and (max_dd is None or max_dd > -0.20):
            risk_level = "Low"
        else:
            risk_level = "Moderate"

        # Valuation status
        pe = (fundamental or {}).get("valuation", {}).get("pe_trailing")
        val_score = (fundamental or {}).get("scores", {}).get("categories", {}).get("valuation")
        if val_score is None:
            valuation_status = "Unavailable"
        elif val_score >= 65:
            valuation_status = "Attractive / Undervalued"
        elif val_score >= 42:
            valuation_status = "Fairly Valued"
        else:
            valuation_status = "Expensive"

        # Recommendation label with mandatory data quality & risk gates
        mandatory_gate_failed = (not data_quality_passed) or is_stale or (evidence_coverage < 30.0)
        reasons: list[str] = []

        if mandatory_gate_failed:
            if not data_quality_passed:
                reasons.append("Mandatory data validation check failed; BUY CANDIDATE blocked.")
            if is_stale:
                reasons.append("Market data is stale beyond freshness threshold; BUY CANDIDATE blocked.")
            if evidence_coverage < 30.0:
                reasons.append("Insufficient multi-factor evidence coverage (<30%).")
            label = "AVOID" if not data_quality_passed else "WATCHLIST"
        elif overall_score >= 66.0 and risk_level != "High" and (ml_score is None or ml_score >= 48.0):
            label = "BUY CANDIDATE"
            reasons.append(f"Strong multi-factor research score ({overall_score:.1f}/100) with {risk_level.lower()} risk.")
        elif overall_score >= 54.0:
            label = "HOLD" if (tech_score or 50.0) >= 45.0 else "WATCHLIST"
            reasons.append(f"Balanced research profile ({overall_score:.1f}/100); monitor catalysts before adding.")
        elif overall_score >= 42.0:
            label = "WATCHLIST"
            reasons.append(f"Mixed signals ({overall_score:.1f}/100); wait for stronger technical/fundamental confirmation.")
        elif (tech_score is not None and tech_score < 35.0) and (fund_score is not None and fund_score < 42.0):
            label = "EXIT REVIEW"
            reasons.append(f"Weak technical ({tech_score:.1f}) and fundamental ({fund_score:.1f}) alignment.")
        else:
            label = "AVOID"
            reasons.append(f"Low overall research score ({overall_score:.1f}/100) relative to risk.")

        # Positive & Negative factors
        pos_factors: list[str] = []
        neg_factors: list[str] = []

        if fund_score is not None:
            (pos_factors if fund_score >= 60 else neg_factors if fund_score < 45 else pos_factors).append(
                f"Fundamental quality score: {fund_score:.1f}/100"
            )
        if tech_score is not None:
            (pos_factors if tech_score >= 60 else neg_factors).append(
                f"Technical trend & momentum score: {tech_score:.1f}/100"
            )
        if quant_score is not None:
            (pos_factors if quant_score >= 58 else neg_factors).append(
                f"Quantitative risk-adjusted score: {quant_score:.1f}/100"
            )
        if ml_prediction and ml_prediction.get("available"):
            p_pos = ml_prediction["prob_positive_return"]
            exp_r = ml_prediction["expected_return"]
            (pos_factors if p_pos >= 0.54 else neg_factors).append(
                f"ML {ml_prediction['horizon']}d model: {p_pos:.1%} prob positive, est. {exp_r:+.2%}"
            )
            for f in ml_prediction.get("top_positive_factors", [])[:2]:
                pos_factors.append(f"ML driver (+): {f['feature']} ({f['value']})")
            for f in ml_prediction.get("top_negative_factors", [])[:2]:
                neg_factors.append(f"ML drag (-): {f['feature']} ({f['value']})")
        if sent_score is not None:
            (pos_factors if sent_score >= 55 else neg_factors if sent_score <= 45 else pos_factors).append(
                f"News & event sentiment score: {sent_score:.1f}/100"
            )
        neg_factors.extend(risk_flags)

        # Statistical scenarios (strictly derived from ML interval or historical vol — never fabricated targets)
        exp_ret = ml_prediction.get("expected_return") if (ml_prediction and ml_prediction.get("available")) else None
        ci_80 = ml_prediction.get("prediction_interval_80") if (ml_prediction and ml_prediction.get("available")) else None
        if exp_ret is not None and ci_80 and len(ci_80) == 2:
            bull_case = f"Statistical 90th-pct scenario: {ci_80[1]:+.2%} over {ml_prediction['horizon']} sessions (approx INR {current_price * (1 + ci_80[1]):,.2f})."
            base_case = f"Statistical expected scenario: {exp_ret:+.2%} over {ml_prediction['horizon']} sessions (approx INR {current_price * (1 + exp_ret):,.2f})."
            bear_case = f"Statistical 10th-pct scenario: {ci_80[0]:+.2%} over {ml_prediction['horizon']} sessions (approx INR {current_price * (1 + ci_80[0]):,.2f})."
        elif ann_vol is not None:
            # 20-session 1-sigma range fallback
            sig_20 = ann_vol * np.sqrt(20.0 / 252.0)
            bull_case = f"Historical 20-session +1σ statistical move: +{sig_20:.2%} (volatility-implied, not a target)."
            base_case = "Historical neutral drift range around current price pending trained ML horizon."
            bear_case = f"Historical 20-session -1σ statistical move: -{sig_20:.2%} (volatility-implied, not a target)."
        else:
            bull_case = base_case = bear_case = "Insufficient return history to estimate statistical dispersion."

        limitations: list[str] = []
        if fund_score is None:
            limitations.append("Fundamental statements unavailable or not yet fetched.")
        if ml_score is None:
            limitations.append("ML model prediction unavailable for this symbol/horizon.")
        if sent_score is None:
            limitations.append("No recent verified news/announcements available.")
        if pe is not None and pe > 80:
            limitations.append("High trailing P/E increases valuation compression risk.")
        limitations.append("Research classification only; not investment advice or an automated trade order.")

        return {
            "symbol": symbol,
            "company_name": company_name,
            "as_of_date": as_of_date,
            "current_price": round(float(current_price), 2),
            "adjusted_close": round(float(adjusted_close), 2),
            "recommendation": label,
            "overall_research_score": overall_score,
            "evidence_coverage_pct": evidence_coverage,
            "scores": {
                "fundamental_score": fund_score,
                "technical_score": tech_score,
                "quantitative_score": quant_score,
                "ml_score": ml_score,
                "sentiment_score": sent_score,
                "regime_risk_score": regime_risk_score,
            },
            "risk_level": risk_level,
            "valuation_status": valuation_status,
            "expected_return_estimate": exp_ret,
            "uncertainty_interval_80": ci_80,
            "ml_evidence": ml_prediction,
            "key_positive_factors": pos_factors[:6],
            "key_negative_factors": neg_factors[:6],
            "scenarios": {
                "type": "statistical_model_or_historical_dispersion",
                "bull_case": bull_case,
                "base_case": base_case,
                "bear_case": bear_case,
            },
            "reasons": reasons,
            "data_limitations": limitations,
            "data_quality_passed": data_quality_passed,
            "is_stale": is_stale,
        }
