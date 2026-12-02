"""Built-in BharatStock AI Research Assistant (Phase 13).

Answers user research questions strictly using real data stored in the platform
(DuckDB/Parquet OHLCV & features, SQLite data quality, FundamentalAnalyzer,
NewsSentimentEngine, PredictionService, RecommendationEngine, PortfolioManager,
and RiskAnalyzer). Zero paid external LLM dependencies.

Rules:
- Always cites data sources and dates.
- Clearly separates observed facts from statistical model predictions.
- Explicitly states when requested data is unavailable.
- Never fabricates numbers or promises guaranteed returns.
"""

from __future__ import annotations

import re
from typing import Any


class BharatStockAssistant:
    """Deterministic, evidence-grounded local research assistant."""

    NAME_ALIASES: dict[str, str] = {
        "reliance": "RELIANCE",
        "reliance industries": "RELIANCE",
        "tcs": "TCS",
        "tata consultancy": "TCS",
        "hdfc bank": "HDFCBANK",
        "hdfcbank": "HDFCBANK",
        "infosys": "INFY",
        "infy": "INFY",
        "icici bank": "ICICIBANK",
        "icicibank": "ICICIBANK",
        "itc": "ITC",
        "sbi": "SBIN",
        "state bank": "SBIN",
        "bharti airtel": "BHARTIARTL",
        "airtel": "BHARTIARTL",
        "larsen": "LT",
        "l&t": "LT",
        "hindustan unilever": "HINDUNILVR",
        "hul": "HINDUNILVR",
        "kotak": "KOTAKBANK",
        "axis bank": "AXISBANK",
        "maruti": "MARUTI",
        "sun pharma": "SUNPHARMA",
        "titan": "TITAN",
        "wipro": "WIPRO",
        "ntpc": "NTPC",
        "ongc": "ONGC",
        "asian paints": "ASIANPAINT",
        "bajaj finance": "BAJFINANCE",
    }

    @classmethod
    def extract_symbols(cls, query: str, available_symbols: list[str]) -> list[str]:
        q_low = query.lower()
        found: list[str] = []
        avail_set = {s.upper() for s in available_symbols}

        for alias, sym in cls.NAME_ALIASES.items():
            if alias in q_low and sym in avail_set and sym not in found:
                found.append(sym)

        tokens = re.findall(r"\b[A-Z]{2,15}\b", query.upper())
        for tok in tokens:
            if tok in avail_set and tok not in found:
                found.append(tok)
        return found

    def answer(
        self,
        query: str,
        scanner_records: list[dict[str, Any]],
        deep_lookup_fn: Any,
        regime: dict[str, Any],
        portfolio_analytics: dict[str, Any],
        risk_report: dict[str, Any],
        data_quality: dict[str, Any],
    ) -> dict[str, Any]:
        """Route a research question to real platform datasets and synthesize a cited response."""
        q = query.strip()
        q_low = q.lower()
        avail_symbols = [r["symbol"] for r in scanner_records]
        mentioned = self.extract_symbols(q, avail_symbols)

        citations: list[str] = []
        sections: list[str] = []
        facts_only = True

        # 1. Comparison of two stocks
        if len(mentioned) >= 2 and any(w in q_low for w in ("compare", "vs", "versus", "better")):
            s1, s2 = mentioned[0], mentioned[1]
            d1 = deep_lookup_fn(s1)
            d2 = deep_lookup_fn(s2)
            sections.append(self._format_comparison(d1, d2))
            citations.append(f"Market/Feature Parquet & Fundamentals Cache ({s1}, {s2})")
            facts_only = False

        # 2. Data quality issues
        elif any(w in q_low for w in ("data quality", "stale", "missing data", "failed", "quality issue")):
            freshness = data_quality.get("freshness", [])
            stale = [f["symbol"] for f in freshness if f.get("is_stale")]
            failed = [f["symbol"] for f in freshness if not f.get("validation_passed")]
            sections.append(
                f"### Data Quality & Freshness Audit\n"
                f"- **Tracked symbols:** {len(freshness)}\n"
                f"- **Validation failures:** {len(failed)} ({', '.join(failed) if failed else 'None'})\n"
                f"- **Stale symbols (>threshold days):** {len(stale)} ({', '.join(stale) if stale else 'None'})\n"
                f"- **Latest ingestion runs logged:** {len(data_quality.get('runs', []))}"
            )
            citations.append("SQLite metadata.db (data_freshness, ingestion_runs)")

        # 3. Portfolio risk & highest-risk holdings
        elif any(w in q_low for w in ("portfolio", "my holdings", "highest-risk", "highest risk")):
            if not portfolio_analytics.get("has_holdings"):
                sections.append("No holdings are currently recorded in your local portfolio. Add positions in the Portfolio page to analyze concentration, beta, VaR, and risk alerts.")
            else:
                s = portfolio_analytics["summary"]
                rm = portfolio_analytics.get("risk_metrics", {})
                alerts = risk_report.get("alerts", [])
                top_holdings = sorted(
                    portfolio_analytics.get("holdings", []),
                    key=lambda h: h.get("weight_pct", 0.0),
                    reverse=True,
                )
                lines = [
                    "### Portfolio Risk & Holdings Summary",
                    f"- **Current Value:** INR {s['current_value']:,.2f} | **Unrealized P&L:** INR {s['unrealized_pnl']:+,.2f} ({s['unrealized_pnl_pct']:+.2%})",
                    f"- **Portfolio Beta vs NIFTY 50:** {rm.get('portfolio_beta', 'N/A')} | **Ann. Volatility:** {rm.get('annualized_volatility', 0):.1%} | **95% Daily VaR:** {rm.get('var_95_daily', 0):.2%}",
                    f"- **Active Risk Alerts ({len(alerts)}):** " + ("; ".join(a["message"] for a in alerts[:4]) if alerts else "No critical alerts."),
                    "- **Largest Weights:** " + ", ".join(f"{h['symbol']} ({h['weight_pct']:.1%})" for h in top_holdings[:4]),
                ]
                sections.append("\n".join(lines))
            citations.append("SQLite portfolio_holdings & DuckDB v_daily_ohlcv")

        # 4. Market regime
        elif any(w in q_low for w in ("regime", "market overview", "nifty", "market condition")) and not mentioned:
            sections.append(
                f"### Market Regime Assessment (`{regime.get('symbol', '^NSEI')}` as of `{regime.get('as_of_date', 'N/A')}`)\n"
                f"- **Trend Regime:** {regime.get('trend_regime')} | **Volatility:** {regime.get('volatility_regime')} | **Risk Appetite:** {regime.get('risk_appetite')}\n"
                f"- **Statistical GMM State:** {regime.get('statistical_state')} (posterior={regime.get('confidence', 0):.0%})\n"
                + "\n".join(f"- {e}" for e in regime.get("explanation", []))
            )
            citations.append("DuckDB v_daily_ohlcv (^NSEI) & Statistical GMM Regime Classifier")

        # 5. Relative strength leaders
        elif any(w in q_low for w in ("relative strength", "outperform", "momentum", "strongest")):
            ranked = [r for r in scanner_records if r.get("relative_strength_60d") is not None]
            ranked.sort(key=lambda r: r["relative_strength_60d"], reverse=True)
            top = ranked[:5]
            lines = ["### Top Stocks by 60-Session Relative Strength vs NIFTY 50"]
            for r in top:
                lines.append(
                    f"- **{r['symbol']}** (as of `{r['as_of_date']}`): RS(60d) `{r['relative_strength_60d']:+.2%}`, "
                    f"20d Return `{r.get('ret_20d', 0):+.2%}`, Research Score `{r.get('overall_research_score', 0):.1f}/100`"
                )
            if not top:
                lines.append("Relative strength metrics are unavailable for the current dataset.")
            sections.append("\n".join(lines))
            citations.append("DuckDB v_features (relative_strength_60d vs ^NSEI)")

        # 6. Fundamentally strong / ROCE / ROE / undervalued screen
        elif any(w in q_low for w in ("fundamental", "roce", "roe", "undervalued", "strongest stocks", "low debt")):
            ranked = [r for r in scanner_records if r.get("fundamental_score") is not None]
            if "roce" in q_low:
                ranked.sort(key=lambda r: r.get("roce") or -999, reverse=True)
            else:
                ranked.sort(key=lambda r: r["fundamental_score"], reverse=True)
            top = ranked[:5]
            lines = ["### Fundamentally Strong Ranked Stocks (Cached Secondary Financials)"]
            for r in top:
                roce_s = f"{r['roce']:.1%}" if r.get("roce") is not None else "N/A"
                roe_s = f"{r['roe']:.1%}" if r.get("roe") is not None else "N/A"
                pe_s = f"{r['pe_trailing']:.1f}x" if r.get("pe_trailing") is not None else "N/A"
                lines.append(
                    f"- **{r['symbol']}** ({r.get('sector', 'Unknown')}): Fund Score `{r['fundamental_score']:.1f}/100`, "
                    f"ROE `{roe_s}`, ROCE `{roce_s}`, P/E `{pe_s}`, Classification `{r.get('recommendation')}`"
                )
            if not top:
                lines.append("Fundamental snapshots have not been fetched yet or are unavailable.")
            sections.append("\n".join(lines))
            citations.append("SQLite fundamentals_snapshots & RecommendationEngine")

        # 7. Single-stock deep analysis / low-score explanation / ML prediction / news
        elif mentioned:
            sym = mentioned[0]
            deep = deep_lookup_fn(sym)
            sections.append(self._format_single_stock(deep, q_low))
            citations.append(f"Parquet OHLCV/Features, SQLite Fundamentals & News, ML PredictionService ({sym})")
            facts_only = False

        else:
            top_recs = sorted(scanner_records, key=lambda r: r.get("overall_research_score") or 0, reverse=True)[:5]
            lines = [
                f"### Platform Overview ({len(scanner_records)} Tracked Symbols)",
                f"- **Market Regime (`^NSEI`):** {regime.get('trend_regime')} / {regime.get('volatility_regime')} ({regime.get('risk_appetite')})",
                "- **Top Overall Research Scores:** "
                + (", ".join(f"{r['symbol']} ({r['overall_research_score']:.1f} - {r['recommendation']})" for r in top_recs) if top_recs else "None"),
                "- Try asking about a specific stock (e.g., *'Analyze RELIANCE'*), peer comparison (*'Compare HDFCBANK vs ICICIBANK'*), *'Which stocks have strong relative strength?'*, *'Show portfolio risk'*, or *'Identify data quality issues'*.",
            ]
            sections.append("\n".join(lines))
            citations.append("Platform Live Summary")

        disclaimer = (
            "Note: Observed historical prices, ratios, and articles reflect stored sources as of their "
            "respective timestamps. ML probabilities and expected-return ranges are statistical estimates "
            "with inherent uncertainty—not guaranteed returns or investment advice."
        )
        return {
            "query": q,
            "answer_markdown": "\n\n".join(sections),
            "citations": citations,
            "contains_model_estimates": not facts_only,
            "disclaimer": disclaimer,
        }

    def _format_single_stock(self, deep: dict[str, Any], q_low: str) -> str:
        rec = deep.get("recommendation", {})
        tech = deep.get("technical", {})
        quant = deep.get("quantitative", {})
        fund = deep.get("fundamental", {})
        sent = deep.get("sentiment", {})
        preds = deep.get("predictions", {})

        sym = rec.get("symbol") or deep.get("symbol")
        lines = [
            f"### {rec.get('company_name', sym)} (`{sym}`) — Research Summary (Data Date: `{rec.get('as_of_date', 'N/A')}`)",
            f"- **Observed Price:** INR {rec.get('current_price', 'N/A')} | **Classification:** `{rec.get('recommendation')}` | **Overall Score:** `{rec.get('overall_research_score', 0):.1f}/100` | **Risk:** `{rec.get('risk_level')}`",
        ]
        sc = rec.get("scores", {})
        lines.append(
            f"- **Pillar Scores:** Fundamental `{sc.get('fundamental_score')}` | Technical `{sc.get('technical_score')}` | "
            f"Quantitative `{sc.get('quantitative_score')}` | ML `{sc.get('ml_score')}` | Sentiment `{sc.get('sentiment_score')}`"
        )

        if quant.get("available"):
            lines.append(
                f"- **Observed Quantitative Metrics:** Ann. Vol `{quant.get('ann_volatility', 0):.1%}`, "
                f"Sharpe `{quant.get('sharpe_ratio')}`, Max DD `{quant.get('max_drawdown', 0):.1%}`, "
                f"60d RS vs NIFTY 50 `{quant.get('relative_strength_60d', 0):+.2%}`" if quant.get("relative_strength_60d") is not None
                else f"- **Observed Quantitative Metrics:** Ann. Vol `{quant.get('ann_volatility', 0):.1%}`, Sharpe `{quant.get('sharpe_ratio')}`"
            )

        if fund.get("available"):
            prof = fund.get("profitability", {})
            val = fund.get("valuation", {})
            lines.append(
                f"- **Fundamentals (Period `{fund.get('reporting_period', 'N/A')}`):** "
                f"P/E `{val.get('pe_trailing')}`, ROE `{prof.get('roe'):.1%}`" if prof.get("roe") is not None
                else f"- **Fundamentals (Period `{fund.get('reporting_period', 'N/A')}`):** P/E `{val.get('pe_trailing')}`"
            )
        else:
            lines.append("- **Fundamentals:** Unavailable from secondary provider cache.")

        # ML predictions
        if preds:
            p20 = preds.get("20") or next(iter(preds.values()), None)
            if p20 and p20.get("available"):
                lines.append(
                    f"- **Statistical ML Estimate ({p20['horizon']} sessions, `{p20['model_family']}`):** "
                    f"Prob(+) `{p20['prob_positive_return']:.1%}`, Expected `{p20['expected_return']:+.2%}`, "
                    f"80% Interval `[{p20['prediction_interval_80'][0]:+.2%}, {p20['prediction_interval_80'][1]:+.2%}]`, "
                    f"Holdout Accuracy `{p20.get('holdout_accuracy')}`"
                )

        if sent.get("available") and sent.get("articles"):
            top_art = sent["articles"][0]
            lines.append(
                f"- **Latest News/Announcement (`{top_art['source_name']}`, `{top_art['published_at'][:10]}`):** "
                f"{top_art['title']} (`{top_art['sentiment_label']}`, `{top_art['event_type']}`)"
            )

        if "low score" in q_low or "why" in q_low:
            lines.append("- **Key Negative Drivers:** " + ("; ".join(rec.get("key_negative_factors", [])) or "None flagged."))
        lines.append("- **Reasons & Caveats:** " + "; ".join(rec.get("reasons", []) + rec.get("data_limitations", [])[:2]))
        return "\n".join(lines)

    def _format_comparison(self, d1: dict[str, Any], d2: dict[str, Any]) -> str:
        r1, r2 = d1.get("recommendation", {}), d2.get("recommendation", {})
        q1, q2 = d1.get("quantitative", {}), d2.get("quantitative", {})
        f1, f2 = d1.get("fundamental", {}), d2.get("fundamental", {})

        def _fmt(v: Any, pct: bool = False) -> str:
            if v is None:
                return "N/A"
            return f"{v:.2%}" if pct else f"{v}"

        return "\n".join([
            f"### Side-by-Side Comparison: `{r1.get('symbol')}` vs `{r2.get('symbol')}`",
            "| Metric | " + f"{r1.get('symbol')} | {r2.get('symbol')} |",
            "|---|---:|---:|",
            f"| Price (INR) | {_fmt(r1.get('current_price'))} | {_fmt(r2.get('current_price'))} |",
            f"| Research Score | {_fmt(r1.get('overall_research_score'))} | {_fmt(r2.get('overall_research_score'))} |",
            f"| Classification | {r1.get('recommendation')} | {r2.get('recommendation')} |",
            f"| Fundamental Score | {_fmt(r1.get('scores', {}).get('fundamental_score'))} | {_fmt(r2.get('scores', {}).get('fundamental_score'))} |",
            f"| Technical Score | {_fmt(r1.get('scores', {}).get('technical_score'))} | {_fmt(r2.get('scores', {}).get('technical_score'))} |",
            f"| Sharpe Ratio | {_fmt(q1.get('sharpe_ratio'))} | {_fmt(q2.get('sharpe_ratio'))} |",
            f"| 60d RS vs NIFTY 50 | {_fmt(q1.get('relative_strength_60d'), True)} | {_fmt(q2.get('relative_strength_60d'), True)} |",
            f"| Trailing P/E | {_fmt(f1.get('valuation', {}).get('pe_trailing'))} | {_fmt(f2.get('valuation', {}).get('pe_trailing'))} |",
            f"| ROE | {_fmt(f1.get('profitability', {}).get('roe'), True)} | {_fmt(f2.get('profitability', {}).get('roe'), True)} |",
        ])
