"""Fundamental Analysis Engine (Phase 3) for BharatStock AI.

Retrieves publicly available company financial statements and ratios via yfinance
(explicitly labeled as secondary financial data), caches snapshots in SQLite,
computes growth, profitability, financial health, valuation, governance, and
industry-normalized peer comparisons, and produces explainable category scores.

Strict rules:
- Missing financial metrics are NEVER scored as zero / poor performance.
- Reporting period and retrieval freshness are always surfaced.
- Peers are matched strictly within the same sector/industry.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from src.utils.config import AppConfig

logger = logging.getLogger("bharatstock.fundamental_engine")


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _extract_stmt_series(stmt: pd.DataFrame | None, candidates: list[str]) -> list[tuple[str, float]]:
    """Extract chronological (period_label, value) pairs from a yfinance financial statement."""
    if stmt is None or stmt.empty:
        return []
    index_lower = {str(idx).strip().lower(): idx for idx in stmt.index}
    matched_idx = None
    for cand in candidates:
        c_low = cand.lower()
        if c_low in index_lower:
            matched_idx = index_lower[c_low]
            break
    if matched_idx is None:
        return []
    row = stmt.loc[matched_idx]
    items: list[tuple[str, float]] = []
    for col, val in row.items():
        f = _safe_float(val)
        if f is not None:
            label = col.strftime("%Y-%m-%d") if hasattr(col, "strftime") else str(col)[:10]
            items.append((label, f))
    items.sort(key=lambda x: x[0])
    return items


def _latest_and_growth(series: list[tuple[str, float]]) -> tuple[float | None, float | None, float | None]:
    """Return (latest_value, yoy_growth, multi_year_cagr) from chronological series."""
    if not series:
        return None, None, None
    latest = series[-1][1]
    yoy = None
    cagr = None
    if len(series) >= 2 and series[-2][1] not in (None, 0):
        prev = series[-2][1]
        yoy = (latest - prev) / abs(prev)
    if len(series) >= 3 and series[0][1] > 0 and latest > 0:
        n_years = len(series) - 1
        cagr = (latest / series[0][1]) ** (1.0 / n_years) - 1.0
    return latest, yoy, cagr


def _score_band(value: float | None, low_bad: float, high_good: float, invert: bool = False) -> float | None:
    """Linearly map a metric into [10, 95], returning None if value is missing."""
    if value is None:
        return None
    if high_good == low_bad:
        return 50.0
    ratio = (value - low_bad) / (high_good - low_bad)
    if invert:
        ratio = 1.0 - ratio
    return round(float(np.clip(10.0 + ratio * 85.0, 5.0, 95.0)), 2)


class FundamentalAnalyzer:
    """Fetches, caches, analyzes, and scores company fundamentals with industry peer context."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.sqlite_path = config.resolve_path(config.paths.sqlite_metadata_path)
        self.raw_fund_dir = config.resolve_path(config.paths.data_raw) / "fundamentals"
        self.raw_fund_dir.mkdir(parents=True, exist_ok=True)

    def fetch_and_analyze(self, symbol: str, force_refresh: bool = False) -> dict[str, Any]:
        """Load cached fundamental analysis or fetch fresh from yfinance if needed."""
        sym = symbol.upper()
        if not force_refresh:
            cached = self._load_cached(sym)
            if cached is not None:
                return cached

        retrieval_ts = datetime.now(timezone.utc).isoformat()
        ticker_sym = sym if sym.endswith(".NS") or sym.endswith(".BO") else f"{sym}.NS"

        try:
            ticker = yf.Ticker(ticker_sym)
            info = ticker.info or {}
            inc = ticker.income_stmt
            bs = ticker.balance_sheet
            cf = ticker.cashflow
            q_inc = ticker.quarterly_income_stmt
        except Exception as exc:  # noqa: BLE001
            logger.warning("Fundamental fetch failed for %s: %s", sym, exc)
            return self._unavailable_payload(sym, retrieval_ts, reason=str(exc))

        if not info or (info.get("regularMarketPrice") is None and info.get("currentPrice") is None and info.get("marketCap") is None):
            return self._unavailable_payload(sym, retrieval_ts, reason="Provider returned empty fundamental metadata.")

        analysis = self.compute_analysis_from_statements(
            symbol=sym,
            info=info,
            income_stmt=inc,
            balance_sheet=bs,
            cashflow=cf,
            quarterly_income_stmt=q_inc,
            retrieval_timestamp=retrieval_ts,
        )
        self._save_cache(sym, analysis)
        return analysis

    def _unavailable_payload(self, symbol: str, retrieval_ts: str, reason: str) -> dict[str, Any]:
        return {
            "symbol": symbol,
            "available": False,
            "source": "yfinance_fundamentals_secondary",
            "retrieval_timestamp": retrieval_ts,
            "reporting_period": None,
            "reason": reason,
            "business_quality": {},
            "growth": {},
            "profitability": {},
            "financial_health": {},
            "valuation": {},
            "governance": {},
            "statements": {"annual_income": [], "annual_balance": [], "annual_cashflow": [], "quarterly_income": []},
            "scores": {"fundamental_score": None, "coverage_pct": 0.0, "categories": {}, "explanations": [reason]},
            "peer_comparison": {"peers": [], "note": "Insufficient data for peer comparison."},
        }

    def compute_analysis_from_statements(
        self,
        symbol: str,
        info: dict[str, Any],
        income_stmt: pd.DataFrame | None,
        balance_sheet: pd.DataFrame | None,
        cashflow: pd.DataFrame | None,
        quarterly_income_stmt: pd.DataFrame | None = None,
        retrieval_timestamp: str | None = None,
    ) -> dict[str, Any]:
        """Compute full fundamental ratios, statements, and transparent category scores."""
        retrieval_ts = retrieval_timestamp or datetime.now(timezone.utc).isoformat()

        rev_s = _extract_stmt_series(income_stmt, ["Total Revenue", "Operating Revenue", "Revenue"])
        gp_s = _extract_stmt_series(income_stmt, ["Gross Profit"])
        ebit_s = _extract_stmt_series(income_stmt, ["EBIT", "Operating Income"])
        ebitda_s = _extract_stmt_series(income_stmt, ["EBITDA", "Normalized EBITDA"])
        ni_s = _extract_stmt_series(income_stmt, ["Net Income", "Net Income Common Stockholders"])
        int_exp_s = _extract_stmt_series(income_stmt, ["Interest Expense", "Interest Expense Non Operating"])
        eps_s = _extract_stmt_series(income_stmt, ["Diluted EPS", "Basic EPS"])

        equity_s = _extract_stmt_series(balance_sheet, ["Stockholders Equity", "Total Equity Gross Minority Interest", "Common Stock Equity"])
        debt_s = _extract_stmt_series(balance_sheet, ["Total Debt", "Long Term Debt And Capital Lease Obligation"])
        assets_s = _extract_stmt_series(balance_sheet, ["Total Assets"])
        curr_assets_s = _extract_stmt_series(balance_sheet, ["Current Assets"])
        curr_liab_s = _extract_stmt_series(balance_sheet, ["Current Liabilities"])
        cash_s = _extract_stmt_series(balance_sheet, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"])
        inv_s = _extract_stmt_series(balance_sheet, ["Inventory"])

        ocf_s = _extract_stmt_series(cashflow, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
        capex_s = _extract_stmt_series(cashflow, ["Capital Expenditure"])
        fcf_s = _extract_stmt_series(cashflow, ["Free Cash Flow"])

        rev_latest, rev_yoy, rev_cagr = _latest_and_growth(rev_s)
        ni_latest, ni_yoy, ni_cagr = _latest_and_growth(ni_s)
        ebitda_latest, ebitda_yoy, _ = _latest_and_growth(ebitda_s)
        eps_latest, eps_yoy, eps_cagr = _latest_and_growth(eps_s)
        ocf_latest, ocf_yoy, _ = _latest_and_growth(ocf_s)

        equity_latest = equity_s[-1][1] if equity_s else None
        debt_latest = debt_s[-1][1] if debt_s else _safe_float(info.get("totalDebt"))
        assets_latest = assets_s[-1][1] if assets_s else None
        curr_a_latest = curr_assets_s[-1][1] if curr_assets_s else None
        curr_l_latest = curr_liab_s[-1][1] if curr_liab_s else None
        cash_latest = cash_s[-1][1] if cash_s else _safe_float(info.get("totalCash"))
        inv_latest = inv_s[-1][1] if inv_s else 0.0
        ebit_latest = ebit_s[-1][1] if ebit_s else None
        gp_latest = gp_s[-1][1] if gp_s else None
        int_exp_latest = abs(int_exp_s[-1][1]) if int_exp_s else None

        fcf_latest = fcf_s[-1][1] if fcf_s else _safe_float(info.get("freeCashflow"))
        if fcf_latest is None and ocf_latest is not None and capex_s:
            fcf_latest = ocf_latest - abs(capex_s[-1][1])

        reporting_period = rev_s[-1][0] if rev_s else (equity_s[-1][0] if equity_s else None)

        # Profitability ratios (prefer calculated from statements, fallback to info)
        roe = (ni_latest / equity_latest) if (ni_latest is not None and equity_latest and equity_latest > 0) else _safe_float(info.get("returnOnEquity"))
        roa = (ni_latest / assets_latest) if (ni_latest is not None and assets_latest and assets_latest > 0) else _safe_float(info.get("returnOnAssets"))
        cap_employed = (assets_latest - (curr_l_latest or 0.0)) if assets_latest is not None else None
        roce = (ebit_latest / cap_employed) if (ebit_latest is not None and cap_employed and cap_employed > 0) else None
        gross_margin = (gp_latest / rev_latest) if (gp_latest is not None and rev_latest and rev_latest > 0) else _safe_float(info.get("grossMargins"))
        op_margin = (ebit_latest / rev_latest) if (ebit_latest is not None and rev_latest and rev_latest > 0) else _safe_float(info.get("operatingMargins"))
        net_margin = (ni_latest / rev_latest) if (ni_latest is not None and rev_latest and rev_latest > 0) else _safe_float(info.get("profitMargins"))
        ebitda_margin = (ebitda_latest / rev_latest) if (ebitda_latest is not None and rev_latest and rev_latest > 0) else _safe_float(info.get("ebitdaMargins"))

        # Financial health
        debt_to_equity = (debt_latest / equity_latest) if (debt_latest is not None and equity_latest and equity_latest > 0) else _safe_float(info.get("debtToEquity"))
        if debt_to_equity is not None and debt_to_equity > 10 and info.get("debtToEquity") is not None and equity_latest is None:
            # yfinance debtToEquity is often reported as percentage (e.g., 45.2 means 0.452)
            debt_to_equity = debt_to_equity / 100.0
        interest_cov = (ebit_latest / int_exp_latest) if (ebit_latest is not None and int_exp_latest and int_exp_latest > 0) else None
        current_ratio = (curr_a_latest / curr_l_latest) if (curr_a_latest is not None and curr_l_latest and curr_l_latest > 0) else _safe_float(info.get("currentRatio"))
        quick_ratio = ((curr_a_latest - (inv_latest or 0.0)) / curr_l_latest) if (curr_a_latest is not None and curr_l_latest and curr_l_latest > 0) else _safe_float(info.get("quickRatio"))
        working_capital = (curr_a_latest - curr_l_latest) if (curr_a_latest is not None and curr_l_latest is not None) else None

        # Valuation
        market_cap = _safe_float(info.get("marketCap"))
        pe = _safe_float(info.get("trailingPE"))
        forward_pe = _safe_float(info.get("forwardPE"))
        pb = _safe_float(info.get("priceToBook"))
        ps = _safe_float(info.get("priceToSalesTrailing12Months"))
        ev_ebitda = _safe_float(info.get("enterpriseToEbitda"))
        div_yield = _safe_float(info.get("dividendYield"))
        if div_yield is not None and div_yield > 0.25:
            div_yield = div_yield / 100.0
        earnings_yield = (1.0 / pe) if (pe and pe > 0) else None
        fcf_yield = (fcf_latest / market_cap) if (fcf_latest is not None and market_cap and market_cap > 0) else None
        peg = (pe / (eps_yoy * 100.0)) if (pe and pe > 0 and eps_yoy and eps_yoy > 0.02) else _safe_float(info.get("pegRatio"))

        rev_yoy = rev_yoy if rev_yoy is not None else _safe_float(info.get("revenueGrowth"))
        ni_yoy = ni_yoy if ni_yoy is not None else _safe_float(info.get("earningsGrowth"))

        # Governance & ownership
        promoter_pct = _safe_float(info.get("heldPercentInsiders"))
        institutional_pct = _safe_float(info.get("heldPercentInstitutions"))
        audit_risk = _safe_float(info.get("auditRisk"))
        board_risk = _safe_float(info.get("boardRisk"))

        # Category Scores (missing inputs are ignored, NOT penalized)
        growth_parts = [
            _score_band(rev_yoy, -0.05, 0.25),
            _score_band(ni_yoy, -0.10, 0.30),
            _score_band(rev_cagr, 0.0, 0.20),
        ]
        prof_parts = [
            _score_band(roe, 0.05, 0.25),
            _score_band(roce, 0.06, 0.28),
            _score_band(net_margin, 0.02, 0.22),
            _score_band(op_margin, 0.05, 0.30),
        ]
        health_parts = [
            _score_band(debt_to_equity, 0.0, 1.5, invert=True),
            _score_band(current_ratio, 0.8, 2.5),
            _score_band(interest_cov, 1.5, 10.0),
            _score_band(fcf_yield, -0.02, 0.06),
        ]
        val_parts = [
            _score_band(pe, 10.0, 55.0, invert=True) if (pe and pe > 0) else None,
            _score_band(pb, 1.0, 10.0, invert=True) if (pb and pb > 0) else None,
            _score_band(ev_ebitda, 6.0, 32.0, invert=True) if (ev_ebitda and ev_ebitda > 0) else None,
            _score_band(fcf_yield, 0.0, 0.06),
        ]
        gov_parts = [
            _score_band(promoter_pct, 0.15, 0.65),
            _score_band(institutional_pct, 0.05, 0.45),
        ]

        def _agg(parts: list[float | None]) -> float | None:
            valid = [p for p in parts if p is not None]
            return round(float(np.mean(valid)), 2) if valid else None

        cat_scores = {
            "growth_quality": _agg(growth_parts),
            "profitability": _agg(prof_parts),
            "financial_stability": _agg(health_parts),
            "valuation": _agg(val_parts),
            "governance": _agg(gov_parts),
        }
        available_cats = [(k, v) for k, v in cat_scores.items() if v is not None]
        overall_score = round(float(np.mean([v for _, v in available_cats])), 2) if available_cats else None

        all_metrics = [rev_yoy, ni_yoy, roe, roce, net_margin, debt_to_equity, current_ratio, pe, pb, fcf_latest]
        coverage_pct = round(100.0 * sum(m is not None for m in all_metrics) / len(all_metrics), 1)

        explanations: list[str] = []
        if roe is not None:
            explanations.append(f"ROE is {roe:.1%}" + (f" and ROCE is {roce:.1%}." if roce is not None else "."))
        if rev_yoy is not None:
            explanations.append(f"Latest YoY revenue growth: {rev_yoy:+.1%}" + (f"; profit growth: {ni_yoy:+.1%}." if ni_yoy is not None else "."))
        if debt_to_equity is not None:
            explanations.append(f"Debt-to-Equity ratio stands at {debt_to_equity:.2f}x.")
        if pe is not None:
            explanations.append(f"Trailing P/E is {pe:.1f}x" + (f" and P/B is {pb:.2f}x." if pb is not None else "."))
        if coverage_pct < 70.0:
            explanations.append(f"Partial fundamental coverage ({coverage_pct:.0f}%); missing metrics were excluded rather than penalized.")

        # Build tabular statement series for UI display
        def _fmt_table(pairs: dict[str, list[tuple[str, float]]]) -> list[dict[str, Any]]:
            periods = sorted({dt for seq in pairs.values() for dt, _ in seq})
            rows = []
            for p in periods:
                rec: dict[str, Any] = {"period": p}
                for label, seq in pairs.items():
                    lookup = dict(seq)
                    rec[label] = lookup.get(p)
                rows.append(rec)
            return rows

        q_rev_s = _extract_stmt_series(quarterly_income_stmt, ["Total Revenue", "Operating Revenue"])
        q_ni_s = _extract_stmt_series(quarterly_income_stmt, ["Net Income"])

        sector = str(info.get("sector") or "Unknown")
        industry = str(info.get("industry") or "Unknown")

        payload = {
            "symbol": symbol.upper(),
            "available": True,
            "source": "yfinance_fundamentals_secondary",
            "is_official_source": False,
            "retrieval_timestamp": retrieval_ts,
            "reporting_period": reporting_period,
            "business_quality": {
                "company_name": info.get("longName") or info.get("shortName") or symbol.upper(),
                "sector": sector,
                "industry": industry,
                "market_cap": market_cap,
                "full_time_employees": info.get("fullTimeEmployees"),
                "website": info.get("website"),
                "summary": info.get("longBusinessSummary"),
            },
            "growth": {
                "revenue_latest": rev_latest,
                "revenue_yoy": rev_yoy,
                "revenue_cagr": rev_cagr,
                "profit_latest": ni_latest,
                "profit_yoy": ni_yoy,
                "profit_cagr": ni_cagr,
                "eps_latest": eps_latest,
                "eps_yoy": eps_yoy,
                "ebitda_yoy": ebitda_yoy,
                "ocf_yoy": ocf_yoy,
            },
            "profitability": {
                "roe": roe,
                "roce": roce,
                "roa": roa,
                "gross_margin": gross_margin,
                "operating_margin": op_margin,
                "net_margin": net_margin,
                "ebitda_margin": ebitda_margin,
            },
            "financial_health": {
                "debt_to_equity": debt_to_equity,
                "interest_coverage": interest_cov,
                "current_ratio": current_ratio,
                "quick_ratio": quick_ratio,
                "operating_cash_flow": ocf_latest,
                "free_cash_flow": fcf_latest,
                "working_capital": working_capital,
                "total_debt": debt_latest,
                "cash_and_equivalents": cash_latest,
            },
            "valuation": {
                "pe_trailing": pe,
                "pe_forward": forward_pe,
                "pb": pb,
                "ps": ps,
                "ev_ebitda": ev_ebitda,
                "peg": peg,
                "dividend_yield": div_yield,
                "earnings_yield": earnings_yield,
                "fcf_yield": fcf_yield,
            },
            "governance": {
                "promoter_insider_pct": promoter_pct,
                "institutional_pct": institutional_pct,
                "audit_risk": audit_risk,
                "board_risk": board_risk,
                "note": "Shareholding & risk indicators sourced from secondary provider; verify against NSE/BSE filings.",
            },
            "statements": {
                "annual_income": _fmt_table({"revenue": rev_s, "ebit": ebit_s, "ebitda": ebitda_s, "net_income": ni_s}),
                "annual_balance": _fmt_table({"total_assets": assets_s, "total_debt": debt_s, "equity": equity_s, "cash": cash_s}),
                "annual_cashflow": _fmt_table({"operating_cf": ocf_s, "capex": capex_s, "free_cf": fcf_s}),
                "quarterly_income": _fmt_table({"revenue": q_rev_s, "net_income": q_ni_s}),
            },
            "scores": {
                "fundamental_score": overall_score,
                "coverage_pct": coverage_pct,
                "categories": cat_scores,
                "explanations": explanations,
            },
            "peer_comparison": self._build_peer_comparison(symbol.upper(), sector=sector, industry=industry, pe=pe, pb=pb, roe=roe),
        }
        return payload

    def _build_peer_comparison(
        self,
        symbol: str,
        sector: str,
        industry: str,
        pe: float | None,
        pb: float | None,
        roe: float | None,
    ) -> dict[str, Any]:
        """Compare against cached peers in the SAME industry or sector only."""
        if not self.sqlite_path.exists():
            return {"peers": [], "scope": "none", "note": "No cached peers available yet."}

        with sqlite3.connect(self.sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT symbol, company_name, sector, industry, market_cap, payload_json FROM fundamentals_snapshots WHERE symbol != ?",
                (symbol,),
            ).fetchall()

        same_ind = []
        same_sec = []
        for r in rows:
            data = json.loads(r["payload_json"])
            if not data.get("available"):
                continue
            item = {
                "symbol": r["symbol"],
                "company_name": r["company_name"],
                "industry": r["industry"],
                "sector": r["sector"],
                "market_cap": r["market_cap"],
                "pe_trailing": data.get("valuation", {}).get("pe_trailing"),
                "pb": data.get("valuation", {}).get("pb"),
                "roe": data.get("profitability", {}).get("roe"),
                "fundamental_score": data.get("scores", {}).get("fundamental_score"),
            }
            if industry != "Unknown" and r["industry"] == industry:
                same_ind.append(item)
            elif sector != "Unknown" and r["sector"] == sector:
                same_sec.append(item)

        peers = same_ind if same_ind else same_sec
        scope = "industry" if same_ind else ("sector" if same_sec else "none")
        if not peers:
            return {
                "peers": [],
                "scope": "none",
                "note": f"No cached peers found in same industry ({industry}) or sector ({sector}). Unrelated industries are excluded.",
            }

        peer_pes = [p["pe_trailing"] for p in peers if p.get("pe_trailing") and p["pe_trailing"] > 0]
        peer_roes = [p["roe"] for p in peers if p.get("roe") is not None]
        return {
            "scope": scope,
            "group_name": industry if scope == "industry" else sector,
            "peer_median_pe": round(float(np.median(peer_pes)), 2) if peer_pes else None,
            "peer_median_roe": round(float(np.median(peer_roes)), 4) if peer_roes else None,
            "stock_vs_peer_pe": round(pe - float(np.median(peer_pes)), 2) if (pe and peer_pes) else None,
            "stock_vs_peer_roe": round(roe - float(np.median(peer_roes)), 4) if (roe is not None and peer_roes) else None,
            "peers": peers[:10],
            "note": f"Compared strictly against {len(peers)} {scope} peer(s) in {industry if scope == 'industry' else sector}.",
        }

    def _save_cache(self, symbol: str, payload: dict[str, Any]) -> None:
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO fundamentals_snapshots
                (symbol, company_name, sector, industry, market_cap, reporting_period, source, retrieval_timestamp, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol,
                    payload["business_quality"].get("company_name"),
                    payload["business_quality"].get("sector"),
                    payload["business_quality"].get("industry"),
                    payload["business_quality"].get("market_cap"),
                    payload.get("reporting_period"),
                    payload.get("source", "yfinance_fundamentals_secondary"),
                    payload.get("retrieval_timestamp"),
                    json.dumps(payload, default=str),
                ),
            )

    def _load_cached(self, symbol: str) -> dict[str, Any] | None:
        if not self.sqlite_path.exists():
            return None
        with sqlite3.connect(self.sqlite_path) as conn:
            row = conn.execute(
                "SELECT payload_json FROM fundamentals_snapshots WHERE symbol = ?",
                (symbol,),
            ).fetchone()
            if row:
                data = json.loads(row[0])
                # Refresh peer comparison dynamically against current cache
                bq = data.get("business_quality", {})
                val = data.get("valuation", {})
                prof = data.get("profitability", {})
                data["peer_comparison"] = self._build_peer_comparison(
                    symbol,
                    sector=bq.get("sector", "Unknown"),
                    industry=bq.get("industry", "Unknown"),
                    pe=val.get("pe_trailing"),
                    pb=val.get("pb"),
                    roe=prof.get("roe"),
                )
                return data
        return None
