"""Risk Management Engine (Phase 9) for BharatStock AI.

Detects portfolio concentration, volatility, correlation, liquidity, drawdown,
deteriorating fundamental, and negative corporate-event risks, plus stress scenarios.
Never automatically rebalances or places trades.
"""

from __future__ import annotations

from typing import Any


class RiskAnalyzer:
    """Evaluates portfolio & position-level risks and generates actionable alerts."""

    @staticmethod
    def analyze_portfolio_risk(
        portfolio_analytics: dict[str, Any],
        stock_recommendations: dict[str, dict[str, Any]] | None = None,
        sentiment_map: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if not portfolio_analytics.get("has_holdings"):
            return {
                "overall_risk_level": "N/A",
                "alerts": [],
                "scenarios": [],
                "summary": {},
                "note": "Add holdings to the portfolio to evaluate portfolio risk.",
            }

        holdings = portfolio_analytics.get("holdings", [])
        sectors = portfolio_analytics.get("sector_allocation", [])
        rm = portfolio_analytics.get("risk_metrics", {})
        corr = portfolio_analytics.get("correlation_matrix", {})
        total_val = portfolio_analytics.get("summary", {}).get("current_value", 0.0)
        recs = stock_recommendations or {}
        sents = sentiment_map or {}

        alerts: list[dict[str, Any]] = []

        # 1. Single-stock concentration (>20% warning, >30% high)
        for h in holdings:
            w = float(h.get("weight_pct") or 0.0)
            if w >= 0.30:
                alerts.append({
                    "severity": "high",
                    "category": "Single-Stock Concentration",
                    "symbol": h["symbol"],
                    "message": f"{h['symbol']} accounts for {w:.1%} of portfolio value (>=30% threshold).",
                })
            elif w >= 0.20:
                alerts.append({
                    "severity": "medium",
                    "category": "Single-Stock Concentration",
                    "symbol": h["symbol"],
                    "message": f"{h['symbol']} accounts for {w:.1%} of portfolio value (>=20% guideline).",
                })

            # Weak liquidity
            adv = h.get("adv_20d_inr")
            if adv is not None and h["current_value"] > 0.1 * adv:
                alerts.append({
                    "severity": "medium",
                    "category": "Liquidity Risk",
                    "symbol": h["symbol"],
                    "message": f"Position (INR {h['current_value']:,.0f}) exceeds 10% of 20d ADV (INR {adv:,.0f}).",
                })

            # Deteriorating fundamentals
            rec = recs.get(h["symbol"], {})
            f_score = rec.get("scores", {}).get("fundamental_score")
            if f_score is not None and f_score < 42.0:
                alerts.append({
                    "severity": "medium",
                    "category": "Weak Fundamentals",
                    "symbol": h["symbol"],
                    "message": f"{h['symbol']} has a low fundamental score ({f_score:.1f}/100).",
                })

            # Negative corporate events / governance
            sent = sents.get(h["symbol"], {})
            for ev in sent.get("events_detected", []):
                if ev["event_type"] in {"auditor_resignation", "governance_concern", "regulatory_action", "promoter_pledging"}:
                    alerts.append({
                        "severity": "high",
                        "category": "Corporate Event Alert",
                        "symbol": h["symbol"],
                        "message": f"Recent {ev['event_type'].replace('_', ' ')} detected in news/filings for {h['symbol']}.",
                    })

        # 2. Sector concentration (>35%)
        for s in sectors:
            sw = float(s.get("weight_pct") or 0.0)
            if s["sector"] != "Unknown" and sw >= 0.35:
                alerts.append({
                    "severity": "high" if sw >= 0.50 else "medium",
                    "category": "Sector Concentration",
                    "symbol": s["sector"],
                    "message": f"Sector '{s['sector']}' represents {sw:.1%} of portfolio value (>=35%).",
                })

        # 3. High correlation pairs (>0.75)
        syms = corr.get("symbols", [])
        mat = corr.get("matrix", [])
        for i in range(len(syms)):
            for j in range(i + 1, len(syms)):
                c = mat[i][j]
                if c >= 0.75:
                    alerts.append({
                        "severity": "medium",
                        "category": "High Pairwise Correlation",
                        "symbol": f"{syms[i]}/{syms[j]}",
                        "message": f"{syms[i]} and {syms[j]} have high return correlation ({c:.2f}), reducing diversification.",
                    })

        # 4. Volatility & Drawdown alerts
        ann_vol = rm.get("annualized_volatility")
        max_dd = rm.get("max_drawdown")
        if ann_vol is not None and ann_vol >= 0.28:
            alerts.append({
                "severity": "high" if ann_vol >= 0.35 else "medium",
                "category": "Portfolio Volatility",
                "symbol": "PORTFOLIO",
                "message": f"Annualized portfolio volatility is elevated at {ann_vol:.1%}.",
            })
        if max_dd is not None and max_dd <= -0.25:
            alerts.append({
                "severity": "high" if max_dd <= -0.35 else "medium",
                "category": "Historical Drawdown",
                "symbol": "PORTFOLIO",
                "message": f"Backtested static-weight max drawdown is {max_dd:.1%}.",
            })

        # Scenario stress tests (explicitly documented assumptions)
        beta = rm.get("portfolio_beta") or 1.0
        scenarios = [
            {
                "name": "NIFTY 50 Correction (-10%)",
                "assumption": f"Linear CAPM beta shock using estimated portfolio beta={beta:.2f}",
                "estimated_impact_pct": round(-0.10 * beta, 4),
                "estimated_impact_inr": round(-0.10 * beta * total_val, 2),
            },
            {
                "name": "Severe Market Stress (-20%)",
                "assumption": f"Beta-scaled drawdown with 1.15x correlation-breakdown multiplier",
                "estimated_impact_pct": round(-0.20 * beta * 1.15, 4),
                "estimated_impact_inr": round(-0.20 * beta * 1.15 * total_val, 2),
            },
            {
                "name": "NIFTY 50 Rally (+10%)",
                "assumption": f"Linear CAPM beta upside using estimated portfolio beta={beta:.2f}",
                "estimated_impact_pct": round(0.10 * beta, 4),
                "estimated_impact_inr": round(0.10 * beta * total_val, 2),
            },
        ]

        high_cnt = sum(1 for a in alerts if a["severity"] == "high")
        med_cnt = sum(1 for a in alerts if a["severity"] == "medium")
        overall = "High" if high_cnt >= 2 else ("Elevated" if high_cnt == 1 or med_cnt >= 3 else "Moderate" if med_cnt > 0 else "Low")

        return {
            "overall_risk_level": overall,
            "high_alerts": high_cnt,
            "medium_alerts": med_cnt,
            "alerts": alerts,
            "scenarios": scenarios,
            "summary": rm,
            "note": "Risk metrics use historical static-weight portfolio approximations and do not guarantee future downside bounds.",
        }
