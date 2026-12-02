"""Complete End-to-End Pipeline & Training Runner for BharatStock AI.

Executes:
1. Phase 1: NSE universe discovery + historical OHLCV ingestion + validation + DuckDB/SQLite sync.
2. Phase 2: Point-in-time feature engineering + causality checks + Parquet + DuckDB v_features view.
3. Phase 3 & 5: Fundamental snapshots & news/sentiment caching for target symbols.
4. Phase 4: Market regime classification on NIFTY 50.
5. Phase 6: Multi-horizon ML training, walk-forward benchmarking, calibration & holdout evaluation.
6. Phase 7 & 10: Recommendations generation + walk-forward backtests + reports.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from backtesting.engine import BacktestConfig, BacktestEngine
from src.feature_engineering.engine import FeatureEngine
from src.fundamental_engine.analyzer import FundamentalAnalyzer
from src.pipelines.phase1_pipeline import run_phase1_pipeline
from src.prediction_engine.trainer import MLTrainingEngine, PredictionService
from src.preprocessing.storage import StorageManager
from src.quantitative_engine.metrics import summarize_quantitative_metrics
from src.quantitative_engine.regime import classify_market_regime
from src.recommendation_engine.recommender import RecommendationEngine
from src.sentiment_engine.analyzer import NewsSentimentEngine
from src.technical_engine.indicators import summarize_technical_signals
from src.utils.config import AppConfig, load_config
from src.utils.logging_config import setup_logging

logger = logging.getLogger("bharatstock.pipelines.full")


def run_full_pipeline(
    config: AppConfig,
    symbols: list[str] | None = None,
    years: int | None = None,
    skip_ingestion: bool = False,
    skip_nse_official: bool = True,
    fetch_fundamentals: bool = True,
    fetch_news: bool = True,
    train_models: bool = True,
) -> dict[str, Any]:
    """Execute the integrated BharatStock AI research & ML training pipeline."""
    setup_logging(config.resolve_path(config.paths.logs))
    storage = StorageManager(config)

    phase1_result: dict[str, Any] | None = None
    if not skip_ingestion:
        phase1_result = run_phase1_pipeline(
            config=config,
            symbols=symbols,
            lookback_years=years,
            pilot_mode=True,
            prefer_nse_official=not skip_nse_official,
            include_benchmarks=True,
        )

    all_frames = storage.load_all_symbol_frames(include_indices=True)
    benchmark_df = all_frames.get("^NSEI")
    equity_frames = {k: v for k, v in all_frames.items() if not k.startswith("^")}
    if symbols:
        req = {s.upper() for s in symbols}
        equity_frames = {k: v for k, v in equity_frames.items() if k in req}

    if not equity_frames:
        raise RuntimeError("No processed equity OHLCV data found. Run ingestion first.")

    # Phase 2: Feature engineering
    feat_engine = FeatureEngine(config)
    feature_panel, feat_meta = feat_engine.build_universe_features(
        equity_frames, benchmark_df=benchmark_df, save_parquet=True
    )
    duckdb_counts = storage.refresh_duckdb_views()

    # Phase 3 & 5: Fundamentals & News
    fund_analyzer = FundamentalAnalyzer(config)
    news_engine = NewsSentimentEngine(config)
    fund_map: dict[str, Any] = {}
    news_map: dict[str, Any] = {}
    for sym in sorted(equity_frames.keys()):
        if fetch_fundamentals:
            fund_map[sym] = fund_analyzer.fetch_and_analyze(sym, force_refresh=False)
        if fetch_news:
            cname = (fund_map.get(sym) or {}).get("business_quality", {}).get("company_name")
            news_map[sym] = news_engine.fetch_and_analyze(sym, company_name=cname, force_refresh=False)

    # Phase 4: Market Regime
    breadth = None
    if not feature_panel.empty and "ret_1d" in feature_panel.columns:
        latest_dt = feature_panel["date"].max()
        day_slice = feature_panel[feature_panel["date"] == latest_dt]
        if not day_slice.empty:
            breadth = float((day_slice["ret_1d"] > 0).mean())
    regime = classify_market_regime(benchmark_df, symbol="^NSEI", breadth_adv_ratio=breadth) if benchmark_df is not None else None

    # Phase 6: ML Training across all horizons
    ml_summary: dict[str, Any] | None = None
    if train_models and not feature_panel.empty:
        trainer = MLTrainingEngine(config)
        ml_summary = trainer.train_all_horizons(feature_panel, benchmark_df=benchmark_df)

    # Phase 7: Sample recommendations + Phase 10 Backtest
    pred_service = PredictionService(config)
    rec_engine = RecommendationEngine(config)
    freshness_lookup = {r["symbol"]: r for r in storage.load_freshness_records()}

    recommendations: list[dict[str, Any]] = []
    for sym, sym_feats in feature_panel.groupby("symbol"):
        sym_feats = sym_feats.sort_values("date")
        latest_row = sym_feats.iloc[-1]
        tech_sum = summarize_technical_signals(sym_feats)
        quant_sum = summarize_quantitative_metrics(sym_feats, risk_free_rate_annual=config.ml.risk_free_rate_annual)
        ml_preds = pred_service.predict_all_horizons(sym_feats)
        p20 = ml_preds.get("20") or next(iter(ml_preds.values()), None)
        f_data = fund_map.get(sym) or fund_analyzer.fetch_and_analyze(sym, force_refresh=False)
        n_data = news_map.get(sym) or news_engine.fetch_and_analyze(sym, force_refresh=False)
        fr = freshness_lookup.get(sym, {})
        rec = rec_engine.evaluate_stock(
            symbol=str(sym),
            company_name=f_data.get("business_quality", {}).get("company_name") or str(sym),
            as_of_date=str(latest_row["date"]),
            current_price=float(latest_row["unadjusted_close"]),
            adjusted_close=float(latest_row["adjusted_close"]),
            data_quality_passed=bool(fr.get("validation_passed", 1)),
            is_stale=bool(fr.get("is_stale", 0)),
            fundamental=f_data,
            technical=tech_sum,
            quantitative=quant_sum,
            ml_prediction=p20,
            sentiment=n_data,
            regime=regime.to_dict() if regime else None,
        )
        recommendations.append(rec)

    bt_engine = BacktestEngine(config)
    bt_sma = bt_engine.run_backtest(
        feature_panel,
        benchmark_df=benchmark_df,
        bt_cfg=BacktestConfig(strategy="sma_crossover", max_positions=5, rebalance_every_n_sessions=20, min_holding_sessions=20),
    )
    bt_rs = bt_engine.run_backtest(
        feature_panel,
        benchmark_df=benchmark_df,
        bt_cfg=BacktestConfig(strategy="relative_strength", max_positions=5, rebalance_every_n_sessions=20, min_holding_sessions=20),
    )

    # Persist evaluation summary report
    reports_dir = config.resolve_path(config.paths.reports)
    reports_dir.mkdir(parents=True, exist_ok=True)
    eval_path = reports_dir / "model_evaluation_report.json"
    eval_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "feature_meta": feat_meta,
        "duckdb_counts": duckdb_counts,
        "regime": regime.to_dict() if regime else None,
        "ml_summary": ml_summary,
        "backtests": {
            "sma_crossover": bt_sma["metrics"],
            "relative_strength": bt_rs["metrics"],
            "buy_and_hold": bt_sma["benchmarks"]["buy_and_hold"],
        },
        "recommendations_summary": [
            {
                "symbol": r["symbol"],
                "recommendation": r["recommendation"],
                "overall_score": r["overall_research_score"],
                "risk_level": r["risk_level"],
            }
            for r in sorted(recommendations, key=lambda x: x["overall_research_score"], reverse=True)
        ],
    }
    eval_path.write_text(json.dumps(eval_payload, indent=2, default=str), encoding="utf-8")

    return {
        "phase1": phase1_result,
        "feature_meta": feat_meta,
        "duckdb_counts": duckdb_counts,
        "ml_summary": ml_summary,
        "recommendations": recommendations,
        "backtests": eval_payload["backtests"],
        "eval_report_path": str(eval_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BharatStock AI Full Research & ML Training Pipeline")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--symbols", nargs="*", default=None)
    parser.add_argument("--years", type=int, default=None)
    parser.add_argument("--skip-ingestion", action="store_true")
    parser.add_argument("--try-nse-official", action="store_true", help="Attempt official NSE API before yfinance fallback")
    parser.add_argument("--skip-fundamentals", action="store_true")
    parser.add_argument("--skip-news", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    res = run_full_pipeline(
        config=cfg,
        symbols=args.symbols,
        years=args.years,
        skip_ingestion=args.skip_ingestion,
        skip_nse_official=not args.try_nse_official,
        fetch_fundamentals=not args.skip_fundamentals,
        fetch_news=not args.skip_news,
        train_models=not args.skip_train,
    )

    console = Console()
    console.print("\n[bold cyan]BharatStock AI — Full Pipeline & Training Complete[/bold cyan]")
    console.print(
        f"Features: {res['feature_meta']['rows']} rows across {res['feature_meta']['symbols']} symbols | "
        f"Causality passed: {res['feature_meta']['causality_all_passed']}"
    )
    if res["ml_summary"]:
        table = Table(title="ML Holdout Test Performance (Strictly Chronological)")
        table.add_column("Horizon")
        table.add_column("Model Family")
        table.add_column("Accuracy", justify="right")
        table.add_column("Baseline", justify="right")
        table.add_column("ROC-AUC", justify="right")
        table.add_column("High-Conf Acc", justify="right")
        for h_str, rep in res["ml_summary"]["reports"].items():
            if rep.get("status") != "trained":
                table.add_row(f"{h_str}d", rep.get("status", "skipped"), "-", "-", "-", "-")
                continue
            hm = rep["holdout_positive_metrics"]
            hc = f"{hm['high_confidence_accuracy']:.1%} ({hm['high_confidence_coverage']:.0%})" if hm.get("high_confidence_accuracy") is not None else "N/A"
            table.add_row(
                f"{h_str}d",
                rep["selected_family"],
                f"{hm['accuracy']:.1%}",
                f"{hm['majority_baseline_accuracy']:.1%}",
                f"{hm['roc_auc']:.3f}",
                hc,
            )
        console.print(table)
    console.print(f"Evaluation report saved to: {res['eval_report_path']}")


if __name__ == "__main__":
    main()
