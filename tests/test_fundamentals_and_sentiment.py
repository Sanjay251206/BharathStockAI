"""Tests for Fundamental Analysis Engine and News & Sentiment Engine."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.fundamental_engine.analyzer import FundamentalAnalyzer
from src.sentiment_engine.analyzer import classify_event, score_financial_text
from src.utils.config import load_config


def test_fundamental_ratios_and_missing_value_handling(tmp_path: Path) -> None:
    cfg = load_config(project_root=tmp_path)
    analyzer = FundamentalAnalyzer(cfg)

    inc = pd.DataFrame(
        {
            "2024-03-31": [1000.0, 220.0, 150.0, 10.0],
            "2025-03-31": [1250.0, 300.0, 200.0, 13.5],
        },
        index=["Total Revenue", "EBIT", "Net Income", "Diluted EPS"],
    )
    bs = pd.DataFrame(
        {
            "2024-03-31": [2000.0, 200.0, 1000.0, 600.0, 300.0],
            "2025-03-31": [2400.0, 180.0, 1200.0, 750.0, 300.0],
        },
        index=["Total Assets", "Total Debt", "Stockholders Equity", "Current Assets", "Current Liabilities"],
    )
    cf = pd.DataFrame(
        {
            "2024-03-31": [180.0, -50.0],
            "2025-03-31": [250.0, -60.0],
        },
        index=["Operating Cash Flow", "Capital Expenditure"],
    )
    info = {
        "longName": "Test India Ltd",
        "sector": "Technology",
        "industry": "IT Services",
        "marketCap": 3000.0,
        "trailingPE": 15.0,
        "priceToBook": 2.5,
    }

    res = analyzer.compute_analysis_from_statements("TESTCO", info, inc, bs, cf)
    assert res["available"] is True
    assert round(res["growth"]["revenue_yoy"], 4) == 0.25
    assert round(res["profitability"]["roe"], 4) == round(200.0 / 1200.0, 4)
    assert round(res["financial_health"]["debt_to_equity"], 4) == round(180.0 / 1200.0, 4)
    assert res["financial_health"]["free_cash_flow"] == 190.0
    assert res["scores"]["fundamental_score"] is not None

    # Test missing metrics are not penalized as zero
    sparse = analyzer.compute_analysis_from_statements("SPARSE", {"longName": "Sparse Ltd"}, None, None, None)
    assert sparse["scores"]["coverage_pct"] < 50.0


def test_sentiment_scoring_negation_and_event_classification() -> None:
    pos = score_financial_text("Company beats Q4 profit estimates with strong order win and dividend")
    assert pos["label"] == "positive"
    assert pos["score"] > 0.2

    neg = score_financial_text("SEBI probe and penalty after auditor resignation raises governance concern")
    assert neg["label"] == "negative"
    assert neg["score"] < -0.2

    negated = score_financial_text("Company did not miss profit guidance")
    assert negated["score"] >= 0.0

    ev_type, imp = classify_event("Board approves Q3 quarterly results and interim dividend")
    assert ev_type == "quarterly_results"
    assert imp >= 0.8
