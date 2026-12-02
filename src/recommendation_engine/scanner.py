"""Interactive Stock Scanner & Discovery Engine (Phase 8).

Supports multi-criteria filtering across fundamental, technical, quantitative,
ML, and risk metrics, 11 preset research categories, sorting, pagination, and CSV export.
"""

from __future__ import annotations

import csv
import io
from typing import Any

SCANNER_CATEGORIES: dict[str, dict[str, Any]] = {
    "all": {"label": "All Eligible Stocks", "description": "Full scanned universe with latest available data"},
    "strong_fundamentals": {"label": "Strong Fundamentals", "description": "Fundamental score >= 65"},
    "high_growth": {"label": "High Growth", "description": "Revenue YoY >= 12% or Profit YoY >= 15%"},
    "undervalued_candidates": {"label": "Undervalued Candidates", "description": "Attractive valuation score >= 60 and positive P/E <= 25"},
    "momentum_stocks": {"label": "Momentum Stocks", "description": "20d return > 3%, RSI 50-75, positive trend"},
    "breakout_candidates": {"label": "Breakout Candidates", "description": "Technical score >= 65 and relative volume >= 1.2x"},
    "low_debt": {"label": "Low-Debt Companies", "description": "Debt-to-Equity <= 0.40"},
    "high_quality": {"label": "High-Quality Businesses", "description": "ROE >= 15% and Fundamental score >= 60"},
    "high_relative_strength": {"label": "High Relative Strength", "description": "60d relative strength vs NIFTY 50 > +3%"},
    "high_risk": {"label": "High-Risk Stocks", "description": "Risk level High or annualized volatility >= 35%"},
    "weak_fundamentals": {"label": "Weak Fundamentals", "description": "Fundamental score < 45"},
    "turnaround_candidates": {"label": "Potential Turnaround Candidates", "description": "Weak long-term valuation/fundamental but improving 20d/60d technical momentum"},
}


class StockScanner:
    """Filters, categorizes, sorts, paginates, and exports stock research records."""

    @staticmethod
    def filter_and_sort(
        records: list[dict[str, Any]],
        category: str = "all",
        sector: str | None = None,
        industry: str | None = None,
        risk_level: str | None = None,
        recommendation: str | None = None,
        search: str | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
        min_market_cap: float | None = None,
        max_pe: float | None = None,
        min_roe: float | None = None,
        max_debt_to_equity: float | None = None,
        min_rsi: float | None = None,
        max_rsi: float | None = None,
        min_research_score: float | None = None,
        min_ml_prob: float | None = None,
        sort_by: str = "overall_research_score",
        sort_desc: bool = True,
        page: int = 1,
        page_size: int = 25,
    ) -> dict[str, Any]:
        filtered = []
        search_q = search.strip().lower() if search else None

        for rec in records:
            if search_q:
                hay = f"{rec.get('symbol', '')} {rec.get('company_name', '')} {rec.get('sector', '')} {rec.get('industry', '')}".lower()
                if search_q not in hay:
                    continue
            if sector and sector != "all" and (rec.get("sector") or "").lower() != sector.lower():
                continue
            if industry and industry != "all" and (rec.get("industry") or "").lower() != industry.lower():
                continue
            if risk_level and risk_level != "all" and (rec.get("risk_level") or "").lower() != risk_level.lower():
                continue
            if recommendation and recommendation != "all" and (rec.get("recommendation") or "").upper() != recommendation.upper():
                continue

            price = rec.get("current_price")
            if min_price is not None and (price is None or price < min_price):
                continue
            if max_price is not None and (price is None or price > max_price):
                continue
            mcap = rec.get("market_cap")
            if min_market_cap is not None and (mcap is None or mcap < min_market_cap):
                continue
            pe = rec.get("pe_trailing")
            if max_pe is not None and (pe is None or pe <= 0 or pe > max_pe):
                continue
            roe = rec.get("roe")
            if min_roe is not None and (roe is None or roe < min_roe):
                continue
            d2e = rec.get("debt_to_equity")
            if max_debt_to_equity is not None and (d2e is None or d2e > max_debt_to_equity):
                continue
            rsi = rec.get("rsi_14")
            if min_rsi is not None and (rsi is None or rsi < min_rsi):
                continue
            if max_rsi is not None and (rsi is None or rsi > max_rsi):
                continue
            r_score = rec.get("overall_research_score")
            if min_research_score is not None and (r_score is None or r_score < min_research_score):
                continue
            ml_p = rec.get("ml_prob_positive")
            if min_ml_prob is not None and (ml_p is None or ml_p < min_ml_prob):
                continue

            if not StockScanner._matches_category(rec, category):
                continue

            filtered.append(rec)

        def _sort_key(item: dict[str, Any]) -> tuple[int, Any]:
            val = item.get(sort_by)
            if val is None:
                return (1, 0)
            return (0, val)

        filtered.sort(key=_sort_key, reverse=sort_desc)
        # Keep missing values at bottom even when reverse=True
        if sort_desc:
            non_null = [r for r in filtered if r.get(sort_by) is not None]
            nulls = [r for r in filtered if r.get(sort_by) is None]
            filtered = non_null + nulls

        total = len(filtered)
        start = max(0, (page - 1) * page_size)
        end = start + page_size
        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": max(1, (total + page_size - 1) // page_size),
            "category": category,
            "items": filtered[start:end],
        }

    @staticmethod
    def _matches_category(rec: dict[str, Any], category: str) -> bool:
        if not category or category == "all":
            return True
        f_score = rec.get("fundamental_score")
        t_score = rec.get("technical_score")
        val_score = rec.get("valuation_score")
        rev_g = rec.get("revenue_yoy")
        prof_g = rec.get("profit_yoy")
        pe = rec.get("pe_trailing")
        roe = rec.get("roe")
        d2e = rec.get("debt_to_equity")
        rsi = rec.get("rsi_14")
        ret20 = rec.get("ret_20d")
        rel_vol = rec.get("relative_volume_20")
        rs60 = rec.get("relative_strength_60d")
        vol = rec.get("ann_volatility")

        if category == "strong_fundamentals":
            return f_score is not None and f_score >= 65.0
        if category == "high_growth":
            return (rev_g is not None and rev_g >= 0.12) or (prof_g is not None and prof_g >= 0.15)
        if category == "undervalued_candidates":
            return (val_score is not None and val_score >= 60.0) or (pe is not None and 0 < pe <= 25.0)
        if category == "momentum_stocks":
            return (ret20 is not None and ret20 > 0.03) and (rsi is not None and 50.0 <= rsi <= 75.0)
        if category == "breakout_candidates":
            return (t_score is not None and t_score >= 65.0) and (rel_vol is not None and rel_vol >= 1.2)
        if category == "low_debt":
            return d2e is not None and d2e <= 0.40
        if category == "high_quality":
            return (roe is not None and roe >= 0.15) and (f_score is not None and f_score >= 60.0)
        if category == "high_relative_strength":
            return rs60 is not None and rs60 > 0.03
        if category == "high_risk":
            return rec.get("risk_level") == "High" or (vol is not None and vol >= 0.35)
        if category == "weak_fundamentals":
            return f_score is not None and f_score < 45.0
        if category == "turnaround_candidates":
            return (f_score is not None and f_score < 55.0) and (t_score is not None and t_score >= 60.0) and (ret20 is not None and ret20 > 0.0)
        return True

    @staticmethod
    def to_csv(records: list[dict[str, Any]]) -> str:
        """Export scanner rows to CSV string."""
        if not records:
            return ""
        cols = [
            "symbol",
            "company_name",
            "sector",
            "industry",
            "as_of_date",
            "current_price",
            "recommendation",
            "overall_research_score",
            "fundamental_score",
            "technical_score",
            "quantitative_score",
            "ml_score",
            "ml_prob_positive",
            "sentiment_score",
            "risk_level",
            "pe_trailing",
            "roe",
            "debt_to_equity",
            "rsi_14",
            "ret_20d",
            "relative_strength_60d",
            "ann_volatility",
        ]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow(r)
        return buf.getvalue()
