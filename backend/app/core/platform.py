"""Central platform service container and cached analytics builder for FastAPI."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtesting.engine import BacktestConfig, BacktestEngine
from src.explanation_engine.assistant import BharatStockAssistant
from src.feature_engineering.engine import FeatureEngine
from src.fundamental_engine.analyzer import FundamentalAnalyzer
from src.prediction_engine.trainer import MLTrainingEngine, PredictionService
from src.preprocessing.storage import StorageManager
from src.quantitative_engine.metrics import summarize_quantitative_metrics
from src.quantitative_engine.regime import classify_market_regime
from src.recommendation_engine.recommender import RecommendationEngine
from src.recommendation_engine.scanner import SCANNER_CATEGORIES, StockScanner
from src.risk_engine.analyzer import RiskAnalyzer
from src.sentiment_engine.analyzer import NewsSentimentEngine
from src.technical_engine.indicators import summarize_technical_signals
from src.utils.config import AppConfig, RecommendationWeights, load_config


def clean_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf/numpy scalars with JSON-safe Python primitives."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if pd.isna(obj):
        return None
    return obj


class PlatformContext:
    """Holds shared engines, config, TTL cache, and background job status."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_config()
        self.storage = StorageManager(self.config)
        self.feature_engine = FeatureEngine(self.config)
        self.fundamental = FundamentalAnalyzer(self.config)
        self.sentiment = NewsSentimentEngine(self.config)
        self.prediction = PredictionService(self.config)
        self.trainer = MLTrainingEngine(self.config)
        self.recommender = RecommendationEngine(self.config)
        self.backtester = BacktestEngine(self.config)
        self.assistant = BharatStockAssistant()
        from src.portfolio_engine.manager import PortfolioManager
        self.portfolio = PortfolioManager(self.config, storage=self.storage)

        self._lock = threading.Lock()
        self._build_lock = threading.Lock()
        self._cache_ts: float = 0.0
        self._cache_ttl_sec: float = 120.0
        self._panel_cache: pd.DataFrame | None = None
        self._scanner_cache: list[dict[str, Any]] | None = None
        self._deep_cache: dict[str, dict[str, Any]] = {}
        self.job_status: dict[str, Any] = {"running": False, "last_job": None, "last_error": None}

    def invalidate_cache(self) -> None:
        with self._lock:
            self._panel_cache = None
            self._scanner_cache = None
            self._deep_cache.clear()
            self._cache_ts = 0.0
            self.prediction.clear_cache()

    def load_feature_panel(self) -> pd.DataFrame:
        with self._lock:
            if self._panel_cache is not None and (time.monotonic() - self._cache_ts) < self._cache_ttl_sec:
                return self._panel_cache
        panel_path = self.storage.features_dir / "features_panel.parquet"
        if panel_path.exists():
            panel = pd.read_parquet(panel_path)
        else:
            frames = self.storage.load_all_symbol_frames(include_indices=True)
            bench = frames.get("^NSEI")
            eq = {k: v for k, v in frames.items() if not k.startswith("^")}
            if not eq:
                return pd.DataFrame()
            panel, _ = self.feature_engine.build_universe_features(eq, benchmark_df=bench, save_parquet=True)
        with self._lock:
            self._panel_cache = panel
            if self._cache_ts == 0.0:
                self._cache_ts = time.monotonic()
        return panel

    def get_market_regime(self, panel: pd.DataFrame | None = None) -> dict[str, Any]:
        bench_df = self.storage.load_symbol_ohlcv("^NSEI")
        breadth = None
        if panel is not None and not panel.empty and "ret_1d" in panel.columns:
            latest_dt = panel["date"].max()
            day_slice = panel[panel["date"] == latest_dt]
            if not day_slice.empty:
                breadth = float((day_slice["ret_1d"] > 0).mean())
        res = classify_market_regime(bench_df, symbol="^NSEI", breadth_adv_ratio=breadth)
        return clean_json(res.to_dict())

    def get_stock_deep_analysis(self, symbol: str, fetch_live_if_missing: bool = False) -> dict[str, Any]:
        sym = symbol.strip().upper()
        now = time.monotonic()
        with self._lock:
            if sym in self._deep_cache and (now - self._cache_ts) < self._cache_ttl_sec:
                return self._deep_cache[sym]

        panel = self.load_feature_panel()
        sym_feats = panel[panel["symbol"] == sym].sort_values("date") if not panel.empty else pd.DataFrame()
        if sym_feats.empty:
            ohlcv = self.storage.load_symbol_ohlcv(sym)
            if ohlcv.empty:
                return {"symbol": sym, "available": False, "error": f"No processed market data found for {sym}."}
            bench_df = self.storage.load_symbol_ohlcv("^NSEI")
            sym_feats = self.feature_engine.build_symbol_features(ohlcv, benchmark_df=bench_df)

        latest = sym_feats.iloc[-1]
        tech_sum = summarize_technical_signals(sym_feats)
        quant_sum = summarize_quantitative_metrics(sym_feats, risk_free_rate_annual=self.config.ml.risk_free_rate_annual)
        fund_data = (
            self.fundamental.fetch_and_analyze(sym, force_refresh=False)
            if fetch_live_if_missing
            else (self.fundamental._load_cached(sym) or self.fundamental._unavailable_payload(sym, "", "Fundamental snapshot not yet cached."))
        )
        news_articles = self.sentiment._load_articles(sym)
        if not news_articles and fetch_live_if_missing:
            cname = fund_data.get("business_quality", {}).get("company_name")
            sent_data = self.sentiment.fetch_and_analyze(sym, company_name=cname, force_refresh=False)
        else:
            sent_data = self.sentiment.summarize_articles(sym, news_articles)

        preds = self.prediction.predict_all_horizons(sym_feats)
        primary_pred = preds.get("20") or preds.get("5") or next(iter(preds.values()), None)
        regime = self.get_market_regime(panel)
        freshness = {r["symbol"]: r for r in self.storage.load_freshness_records()}.get(sym, {})

        cname = fund_data.get("business_quality", {}).get("company_name") or sym
        rec = self.recommender.evaluate_stock(
            symbol=sym,
            company_name=cname,
            as_of_date=str(latest["date"]),
            current_price=float(latest["unadjusted_close"]),
            adjusted_close=float(latest["adjusted_close"]),
            data_quality_passed=bool(freshness.get("validation_passed", 1)),
            is_stale=bool(freshness.get("is_stale", 0)),
            fundamental=fund_data,
            technical=tech_sum,
            quantitative=quant_sum,
            ml_prediction=primary_pred,
            sentiment=sent_data,
            regime=regime,
        )

        payload = clean_json({
            "symbol": sym,
            "available": True,
            "as_of_date": str(latest["date"]),
            "freshness": freshness,
            "recommendation": rec,
            "technical": tech_sum,
            "quantitative": quant_sum,
            "fundamental": fund_data,
            "sentiment": sent_data,
            "predictions": preds,
            "regime": regime,
        })
        with self._lock:
            self._deep_cache[sym] = payload
            if self._cache_ts == 0.0:
                self._cache_ts = now
        return payload

    def get_scanner_records(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            if self._scanner_cache is not None and (now - self._cache_ts) < self._cache_ttl_sec:
                return self._scanner_cache

        with self._build_lock:
            now = time.monotonic()
            with self._lock:
                if self._scanner_cache is not None and (now - self._cache_ts) < self._cache_ttl_sec:
                    return self._scanner_cache

            panel = self.load_feature_panel()
            if panel.empty:
                return []

            regime = self.get_market_regime(panel)
            freshness_map = {r["symbol"]: r for r in self.storage.load_freshness_records()}

            # Load cached fundamentals & news in bulk from SQLite for speed
            fund_cache: dict[str, dict[str, Any]] = {}
            news_cache: dict[str, list[dict[str, Any]]] = {}
            if self.storage.sqlite_path.exists():
                with sqlite3.connect(self.storage.sqlite_path) as conn:
                    conn.row_factory = sqlite3.Row
                    for r in conn.execute("SELECT symbol, payload_json FROM fundamentals_snapshots").fetchall():
                        fund_cache[r["symbol"]] = json.loads(r["payload_json"])
                    for r in conn.execute("SELECT * FROM news_articles ORDER BY published_at DESC").fetchall():
                        news_cache.setdefault(r["symbol"], []).append(dict(r))

            active_horizons = self.prediction.get_active_horizons()
            primary_h = 20 if 20 in active_horizons else (active_horizons[0] if active_horizons else None)

            records: list[dict[str, Any]] = []
            for sym, grp in panel.groupby("symbol"):
                sym_s = str(sym)
                grp = grp.sort_values("date")
                latest = grp.iloc[-1]
                tech = summarize_technical_signals(grp)
                quant = summarize_quantitative_metrics(grp, risk_free_rate_annual=self.config.ml.risk_free_rate_annual)
                fund = fund_cache.get(sym_s)
                sent = self.sentiment.summarize_articles(sym_s, news_cache.get(sym_s, []))
                primary_pred = (
                    self.prediction.predict_row(grp, primary_h, include_shap=False)
                    if primary_h is not None
                    else None
                )
                fr = freshness_map.get(sym_s, {})

                cname = (fund or {}).get("business_quality", {}).get("company_name") or sym_s
                rec = self.recommender.evaluate_stock(
                    symbol=sym_s,
                    company_name=cname,
                    as_of_date=str(latest["date"]),
                    current_price=float(latest["unadjusted_close"]),
                    adjusted_close=float(latest["adjusted_close"]),
                    data_quality_passed=bool(fr.get("validation_passed", 1)),
                    is_stale=bool(fr.get("is_stale", 0)),
                    fundamental=fund,
                    technical=tech,
                    quantitative=quant,
                    ml_prediction=primary_pred,
                    sentiment=sent,
                    regime=regime,
                )

                bq = (fund or {}).get("business_quality", {})
                val = (fund or {}).get("valuation", {})
                prof = (fund or {}).get("profitability", {})
                gr = (fund or {}).get("growth", {})
                fh = (fund or {}).get("financial_health", {})

                records.append(clean_json({
                    "symbol": sym_s,
                    "company_name": cname,
                    "sector": bq.get("sector") or "Unknown",
                    "industry": bq.get("industry") or "Unknown",
                    "market_cap": bq.get("market_cap"),
                    "as_of_date": str(latest["date"]),
                    "current_price": rec["current_price"],
                    "adjusted_close": rec["adjusted_close"],
                    "ret_1d": latest.get("ret_1d"),
                    "ret_20d": latest.get("ret_20d"),
                    "ret_60d": latest.get("ret_60d"),
                    "relative_volume_20": latest.get("relative_volume_20"),
                    "rsi_14": tech.get("rsi_14"),
                    "macd_hist": tech.get("macd_hist"),
                    "trend_direction": tech.get("trend_direction"),
                    "ann_volatility": quant.get("ann_volatility"),
                    "sharpe_ratio": quant.get("sharpe_ratio"),
                    "max_drawdown": quant.get("max_drawdown"),
                    "relative_strength_60d": quant.get("relative_strength_60d"),
                    "pe_trailing": val.get("pe_trailing"),
                    "pb": val.get("pb"),
                    "roe": prof.get("roe"),
                    "roce": prof.get("roce"),
                    "revenue_yoy": gr.get("revenue_yoy"),
                    "profit_yoy": gr.get("profit_yoy"),
                    "debt_to_equity": fh.get("debt_to_equity"),
                    "fundamental_score": rec["scores"]["fundamental_score"],
                    "valuation_score": (fund or {}).get("scores", {}).get("categories", {}).get("valuation"),
                    "technical_score": rec["scores"]["technical_score"],
                    "quantitative_score": rec["scores"]["quantitative_score"],
                    "ml_score": rec["scores"]["ml_score"],
                    "ml_prob_positive": primary_pred.get("prob_positive_return") if primary_pred and primary_pred.get("available") else None,
                    "ml_expected_return": primary_pred.get("expected_return") if primary_pred and primary_pred.get("available") else None,
                    "sentiment_score": rec["scores"]["sentiment_score"],
                    "overall_research_score": rec["overall_research_score"],
                    "recommendation": rec["recommendation"],
                    "risk_level": rec["risk_level"],
                    "valuation_status": rec["valuation_status"],
                    "data_quality_passed": rec["data_quality_passed"],
                    "is_stale": rec["is_stale"],
                }))

            with self._lock:
                self._scanner_cache = records
                self._cache_ts = time.monotonic()
            return records

    def get_data_quality_payload(self) -> dict[str, Any]:
        reports_dir = self.config.resolve_path(self.config.paths.reports)
        quality_json = reports_dir / "data_quality_report.json"
        reliability_json = reports_dir / "source_reliability_report.json"
        quality_rep = json.loads(quality_json.read_text(encoding="utf-8")) if quality_json.exists() else {}
        rel_rep = json.loads(reliability_json.read_text(encoding="utf-8")) if reliability_json.exists() else {}
        return clean_json({
            "freshness": self.storage.load_freshness_records(),
            "runs": self.storage.load_ingestion_runs(limit=15),
            "attempts": self.storage.load_ingestion_attempts(limit=50),
            "quality_report": quality_rep,
            "reliability_report": rel_rep,
            "duckdb_views": self.storage.refresh_duckdb_views(),
        })
