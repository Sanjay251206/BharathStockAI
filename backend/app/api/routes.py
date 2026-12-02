"""FastAPI API routes for BharatStock AI (Phase 11)."""

from __future__ import annotations

import json
import sqlite3
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from fastapi.responses import PlainTextResponse

from backend.app.core.platform import PlatformContext, clean_json
from backend.app.core.security import require_local_or_token, validate_symbol_param
from backend.app.schemas.api_models import (
    AssistantQueryRequest,
    BacktestRequest,
    DataRefreshRequest,
    HoldingCreateRequest,
    HoldingSellRequest,
    WeightsUpdateRequest,
)
from backtesting.engine import BacktestConfig
from src.pipelines.full_pipeline import run_full_pipeline
from src.recommendation_engine.scanner import SCANNER_CATEGORIES, StockScanner
from src.risk_engine.analyzer import RiskAnalyzer
from src.utils.config import RecommendationWeights

router = APIRouter(prefix="/api")

_ctx_instance: PlatformContext | None = None


def get_platform() -> PlatformContext:
    global _ctx_instance
    if _ctx_instance is None:
        _ctx_instance = PlatformContext()
    return _ctx_instance


def set_platform(ctx: PlatformContext) -> None:
    global _ctx_instance
    _ctx_instance = ctx


@router.get("/health")
def health(ctx: PlatformContext = Depends(get_platform)) -> dict:
    symbols = ctx.storage.list_available_symbols(include_indices=False)
    horizons = ctx.prediction.get_active_horizons()
    return clean_json({
        "status": "ok",
        "project": ctx.config.project.name,
        "version": ctx.config.project.version,
        "symbols_count": len(symbols),
        "active_model_horizons": horizons,
        "job_status": ctx.job_status,
    })


@router.get("/market/overview")
def market_overview(ctx: PlatformContext = Depends(get_platform)) -> dict:
    panel = ctx.load_feature_panel()
    records = ctx.get_scanner_records()
    regime = ctx.get_market_regime(panel)

    indices = []
    for idx_cfg in ctx.config.universe.benchmark_indices:
        df = ctx.storage.load_symbol_ohlcv(idx_cfg.symbol)
        if not df.empty:
            df = df.sort_values("date")
            last_close = float(df["adjusted_close"].iloc[-1])
            prev_close = float(df["adjusted_close"].iloc[-2]) if len(df) >= 2 else last_close
            chg = (last_close / prev_close - 1.0) if prev_close > 0 else 0.0
            ret_20 = (last_close / float(df["adjusted_close"].iloc[-21]) - 1.0) if len(df) >= 21 else None
            series = [
                {"date": str(r["date"]), "close": round(float(r["adjusted_close"]), 2)}
                for _, r in df.tail(180).iterrows()
            ]
            indices.append({
                "symbol": idx_cfg.symbol,
                "name": idx_cfg.name,
                "as_of_date": str(df["date"].iloc[-1]),
                "close": round(last_close, 2),
                "change_1d_pct": round(chg, 4),
                "change_20d_pct": round(ret_20, 4) if ret_20 is not None else None,
                "history": series,
            })

    advancers = sum(1 for r in records if (r.get("ret_1d") or 0) > 0)
    decliners = sum(1 for r in records if (r.get("ret_1d") or 0) < 0)
    unchanged = max(0, len(records) - advancers - decliners)

    # Sector performance aggregation
    sec_buckets: dict[str, list[float]] = {}
    for r in records:
        sec = r.get("sector") or "Unknown"
        if r.get("ret_20d") is not None:
            sec_buckets.setdefault(sec, []).append(float(r["ret_20d"]))
    sector_perf = sorted(
        [
            {"sector": sec, "avg_ret_20d": round(sum(vals) / len(vals), 4), "stock_count": len(vals)}
            for sec, vals in sec_buckets.items()
        ],
        key=lambda x: x["avg_ret_20d"],
        reverse=True,
    )

    # Latest news across universe
    market_news = []
    if ctx.storage.sqlite_path.exists():
        with sqlite3.connect(ctx.storage.sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM news_articles ORDER BY published_at DESC LIMIT 12"
            ).fetchall()
            market_news = [dict(r) for r in rows]

    top_gainers = sorted([r for r in records if r.get("ret_1d") is not None], key=lambda x: x["ret_1d"], reverse=True)[:5]
    top_losers = sorted([r for r in records if r.get("ret_1d") is not None], key=lambda x: x["ret_1d"])[:5]

    return clean_json({
        "indices": indices,
        "regime": regime,
        "breadth": {
            "total": len(records),
            "advancers": advancers,
            "decliners": decliners,
            "unchanged": unchanged,
            "advance_decline_ratio": round(advancers / max(decliners, 1), 2),
        },
        "sector_performance": sector_perf,
        "top_gainers": top_gainers,
        "top_losers": top_losers,
        "market_news": market_news,
    })


@router.get("/universe")
def get_universe(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
    search: Optional[str] = None,
    eligible_only: bool = True,
    ctx: PlatformContext = Depends(get_platform),
) -> dict:
    df = ctx.storage.query_duckdb("SELECT * FROM v_nse_universe")
    if df.empty:
        return {"total": 0, "page": page, "page_size": page_size, "items": []}
    if eligible_only and "is_eligible" in df.columns:
        df = df[df["is_eligible"] == True]  # noqa: E712
    if search:
        q = search.strip().lower()
        df = df[
            df["symbol"].astype(str).str.lower().str.contains(q, na=False)
            | df["company_name"].astype(str).str.lower().str.contains(q, na=False)
        ]
    total = len(df)
    start = (page - 1) * page_size
    page_df = df.iloc[start : start + page_size]
    return clean_json({
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": page_df.to_dict(orient="records"),
    })


@router.get("/stocks/{symbol}")
def get_stock_detail(
    symbol: str,
    fetch_live: bool = Query(False),
    ctx: PlatformContext = Depends(get_platform),
) -> dict:
    clean_sym = validate_symbol_param(symbol)
    res = ctx.get_stock_deep_analysis(clean_sym, fetch_live_if_missing=fetch_live)
    if not res.get("available"):
        raise HTTPException(status_code=404, detail=res.get("error", f"Symbol {clean_sym} not found"))
    return res


@router.get("/stocks/{symbol}/history")
def get_stock_history(
    symbol: str,
    limit: int = Query(252, ge=10, le=3000),
    ctx: PlatformContext = Depends(get_platform),
) -> dict:
    sym = validate_symbol_param(symbol)
    panel = ctx.load_feature_panel()
    if not panel.empty:
        sub = panel[panel["symbol"] == sym].sort_values("date").tail(limit)
    else:
        sub = ctx.storage.load_symbol_ohlcv(sym).sort_values("date").tail(limit)
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"No price history for {sym}")

    cols = [
        c for c in (
            "date", "open", "high", "low", "unadjusted_close", "adjusted_close", "volume",
            "sma_20", "sma_50", "sma_200", "ema_12", "ema_26", "rsi_14", "macd",
            "macd_signal", "macd_hist", "bb_upper", "bb_mid", "bb_lower", "atr_14",
            "relative_strength_60d", "ret_1d",
        )
        if c in sub.columns
    ]
    return clean_json({"symbol": sym, "rows": len(sub), "history": sub[cols].to_dict(orient="records")})


@router.get("/scanner")
def stock_scanner(
    category: str = "all",
    sector: Optional[str] = None,
    industry: Optional[str] = None,
    risk_level: Optional[str] = None,
    recommendation: Optional[str] = None,
    search: Optional[str] = None,
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
    max_pe: Optional[float] = None,
    min_roe: Optional[float] = None,
    max_debt_to_equity: Optional[float] = None,
    min_rsi: Optional[float] = None,
    max_rsi: Optional[float] = None,
    min_research_score: Optional[float] = None,
    min_ml_prob: Optional[float] = None,
    sort_by: str = "overall_research_score",
    sort_desc: bool = True,
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=200),
    ctx: PlatformContext = Depends(get_platform),
) -> dict:
    records = ctx.get_scanner_records()
    res = StockScanner.filter_and_sort(
        records=records,
        category=category,
        sector=sector,
        industry=industry,
        risk_level=risk_level,
        recommendation=recommendation,
        search=search,
        min_price=min_price,
        max_price=max_price,
        max_pe=max_pe,
        min_roe=min_roe,
        max_debt_to_equity=max_debt_to_equity,
        min_rsi=min_rsi,
        max_rsi=max_rsi,
        min_research_score=min_research_score,
        min_ml_prob=min_ml_prob,
        sort_by=sort_by,
        sort_desc=sort_desc,
        page=page,
        page_size=page_size,
    )
    sectors = sorted({r.get("sector") for r in records if r.get("sector") and r.get("sector") != "Unknown"})
    return clean_json({**res, "categories": SCANNER_CATEGORIES, "available_sectors": sectors})


@router.get("/scanner/export")
def export_scanner_csv(
    category: str = "all",
    ctx: PlatformContext = Depends(get_platform),
) -> PlainTextResponse:
    import re
    safe_cat = re.sub(r"[^a-zA-Z0-9_-]", "", category) or "all"
    records = ctx.get_scanner_records()
    res = StockScanner.filter_and_sort(records=records, category=category, page=1, page_size=5000)
    csv_text = StockScanner.to_csv(res["items"])
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=bharatstock_scanner_{safe_cat}.csv"},
    )


@router.get("/recommendations")
def list_recommendations(
    label: Optional[str] = None,
    ctx: PlatformContext = Depends(get_platform),
) -> dict:
    records = ctx.get_scanner_records()
    if label and label != "all":
        records = [r for r in records if r.get("recommendation", "").upper() == label.upper()]
    records = sorted(records, key=lambda r: r.get("overall_research_score") or 0.0, reverse=True)
    detailed = [ctx.get_stock_deep_analysis(r["symbol"])["recommendation"] for r in records]
    return clean_json({"count": len(detailed), "items": detailed})


@router.get("/news")
def get_news_feed(
    symbol: Optional[str] = None,
    event_type: Optional[str] = None,
    limit: int = Query(50, ge=1, le=200),
    ctx: PlatformContext = Depends(get_platform),
) -> dict:
    if not ctx.storage.sqlite_path.exists():
        return {"count": 0, "articles": []}
    query = "SELECT * FROM news_articles WHERE 1=1"
    params: list = []
    if symbol:
        query += " AND symbol = ?"
        params.append(symbol.upper())
    if event_type and event_type != "all":
        query += " AND event_type = ?"
        params.append(event_type)
    query += " ORDER BY published_at DESC LIMIT ?"
    params.append(limit)
    with sqlite3.connect(ctx.storage.sqlite_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute(query, tuple(params)).fetchall()]
    return clean_json({"count": len(rows), "articles": rows})


@router.get("/portfolio", dependencies=[Depends(require_local_or_token)])
def get_portfolio(ctx: PlatformContext = Depends(get_platform)) -> dict:
    analytics = ctx.portfolio.compute_portfolio_analytics(
        risk_free_rate_annual=ctx.config.ml.risk_free_rate_annual
    )
    return clean_json(analytics)


@router.post("/portfolio/holdings", dependencies=[Depends(require_local_or_token)])
def add_portfolio_holding(req: HoldingCreateRequest, ctx: PlatformContext = Depends(get_platform)) -> dict:
    clean_sym = validate_symbol_param(req.symbol)
    try:
        holding = ctx.portfolio.add_or_update_holding(
            symbol=clean_sym,
            quantity=req.quantity,
            avg_buy_price=req.avg_buy_price,
            purchase_date=req.purchase_date,
            transaction_cost=req.transaction_cost,
            notes=req.notes,
        )
        return clean_json({"status": "saved", "holding": holding})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/portfolio/sell", dependencies=[Depends(require_local_or_token)])
def sell_portfolio_holding(req: HoldingSellRequest, ctx: PlatformContext = Depends(get_platform)) -> dict:
    clean_sym = validate_symbol_param(req.symbol)
    try:
        res = ctx.portfolio.record_sell(
            symbol=clean_sym,
            quantity=req.quantity,
            sell_price=req.sell_price,
            sell_date=req.sell_date,
            transaction_cost=req.transaction_cost,
            notes=req.notes,
        )
        return clean_json({"status": "sold", **res})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/portfolio/holdings/{symbol}", dependencies=[Depends(require_local_or_token)])
def delete_portfolio_holding(symbol: str, ctx: PlatformContext = Depends(get_platform)) -> dict:
    clean_sym = validate_symbol_param(symbol)
    removed = ctx.portfolio.delete_holding(clean_sym)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Holding {clean_sym} not found")
    return {"status": "deleted", "symbol": clean_sym}


@router.get("/risk", dependencies=[Depends(require_local_or_token)])
def get_risk_analysis(ctx: PlatformContext = Depends(get_platform)) -> dict:
    analytics = ctx.portfolio.compute_portfolio_analytics(
        risk_free_rate_annual=ctx.config.ml.risk_free_rate_annual
    )
    recs_map = {
        r["symbol"]: {"scores": {"fundamental_score": r.get("fundamental_score")}}
        for r in ctx.get_scanner_records()
    }
    sent_map = {}
    for h in analytics.get("holdings", []):
        arts = ctx.sentiment._load_articles(h["symbol"])
        sent_map[h["symbol"]] = ctx.sentiment.summarize_articles(h["symbol"], arts)
    risk = RiskAnalyzer.analyze_portfolio_risk(
        analytics, stock_recommendations=recs_map, sentiment_map=sent_map
    )
    return clean_json({"portfolio": analytics, "risk": risk})


@router.post("/backtest")
def run_backtest_api(req: BacktestRequest, ctx: PlatformContext = Depends(get_platform)) -> dict:
    panel = ctx.load_feature_panel()
    if panel.empty:
        raise HTTPException(status_code=400, detail="No feature panel available. Run ingestion first.")
    bench = ctx.storage.load_symbol_ohlcv("^NSEI")
    try:
        res = ctx.backtester.run_backtest(
            feature_panel=panel,
            benchmark_df=bench,
            bt_cfg=BacktestConfig(
                strategy=req.strategy,
                symbols=req.symbols,
                initial_capital=req.initial_capital,
                max_positions=req.max_positions,
                rebalance_every_n_sessions=req.rebalance_every_n_sessions,
                min_holding_sessions=req.min_holding_sessions,
                max_position_weight=req.max_position_weight,
                stop_loss_pct=req.stop_loss_pct,
                take_profit_pct=req.take_profit_pct,
                ml_prob_threshold=req.ml_prob_threshold,
                start_date=req.start_date,
                end_date=req.end_date,
            ),
        )
        return clean_json(res)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/backtest/history")
def list_backtests(ctx: PlatformContext = Depends(get_platform)) -> dict:
    if not ctx.storage.sqlite_path.exists():
        return {"runs": []}
    with sqlite3.connect(ctx.storage.sqlite_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM backtest_runs ORDER BY created_at DESC LIMIT 20"
        ).fetchall()
        runs = [
            {
                "backtest_id": r["backtest_id"],
                "strategy_name": r["strategy_name"],
                "created_at": r["created_at"],
                "config": json.loads(r["config_json"]),
                "metrics": json.loads(r["metrics_json"]),
            }
            for r in rows
        ]
    return clean_json({"runs": runs})


@router.get("/models/performance")
def get_model_performance(ctx: PlatformContext = Depends(get_platform)) -> dict:
    panel = ctx.load_feature_panel()
    rep = ctx.prediction.get_model_performance_report(latest_panel=panel)
    summary_file = ctx.config.resolve_path(ctx.config.paths.models_metadata) / "latest_training_summary.json"
    latest_summary = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else None
    return clean_json({**rep, "latest_summary": latest_summary})


def _bg_run_pipeline(ctx: PlatformContext, req: DataRefreshRequest, train_only: bool = False) -> None:
    ctx.job_status = {"running": True, "last_job": "train" if train_only else "refresh", "last_error": None}
    try:
        run_full_pipeline(
            config=ctx.config,
            symbols=req.symbols,
            years=req.years,
            skip_ingestion=train_only,
            skip_nse_official=not req.try_nse_official,
            fetch_fundamentals=req.fetch_fundamentals and not train_only,
            fetch_news=req.fetch_news and not train_only,
            train_models=True if train_only else req.train_models,
        )
        ctx.invalidate_cache()
        ctx.job_status = {"running": False, "last_job": "completed", "last_error": None}
    except Exception as exc:  # noqa: BLE001
        ctx.job_status = {"running": False, "last_job": "failed", "last_error": str(exc)}


@router.post("/models/train", dependencies=[Depends(require_local_or_token)])
def trigger_model_training(background_tasks: BackgroundTasks, ctx: PlatformContext = Depends(get_platform)) -> dict:
    if ctx.job_status.get("running"):
        return {"status": "already_running", "job_status": ctx.job_status}
    background_tasks.add_task(_bg_run_pipeline, ctx, DataRefreshRequest(train_models=True), True)
    return {"status": "started", "message": "Chronological walk-forward ML training started in background."}


@router.get("/data-quality")
def get_data_quality(ctx: PlatformContext = Depends(get_platform)) -> dict:
    return ctx.get_data_quality_payload()


@router.post("/data/refresh", dependencies=[Depends(require_local_or_token)])
def trigger_data_refresh(
    req: DataRefreshRequest,
    background_tasks: BackgroundTasks,
    ctx: PlatformContext = Depends(get_platform),
) -> dict:
    if ctx.job_status.get("running"):
        return {"status": "already_running", "job_status": ctx.job_status}
    background_tasks.add_task(_bg_run_pipeline, ctx, req, False)
    return {"status": "started", "message": "Incremental data refresh started in background."}


@router.get("/settings")
def get_settings(ctx: PlatformContext = Depends(get_platform)) -> dict:
    return clean_json({
        "project": ctx.config.project.model_dump(),
        "universe": {
            "pilot_symbols": ctx.config.universe.pilot_symbols,
            "benchmark_indices": [b.model_dump() for b in ctx.config.universe.benchmark_indices],
        },
        "ml": ctx.config.ml.model_dump(),
        "recommendation_weights": ctx.config.recommendation_weights.model_dump(),
        "backtest_costs": ctx.config.backtest_costs.model_dump(),
        "job_status": ctx.job_status,
    })


@router.put("/settings/weights", dependencies=[Depends(require_local_or_token)])
def update_weights(req: WeightsUpdateRequest, ctx: PlatformContext = Depends(get_platform)) -> dict:
    total = req.fundamental + req.technical + req.quantitative + req.ml + req.sentiment + req.regime_risk
    if total <= 0:
        raise HTTPException(status_code=400, detail="At least one weight must be positive.")
    ctx.config.recommendation_weights = RecommendationWeights(
        fundamental=round(req.fundamental / total, 4),
        technical=round(req.technical / total, 4),
        quantitative=round(req.quantitative / total, 4),
        ml=round(req.ml / total, 4),
        sentiment=round(req.sentiment / total, 4),
        regime_risk=round(req.regime_risk / total, 4),
    )
    ctx.invalidate_cache()
    return clean_json({"status": "updated", "recommendation_weights": ctx.config.recommendation_weights.model_dump()})


@router.post("/assistant/query")
def assistant_query(req: AssistantQueryRequest, ctx: PlatformContext = Depends(get_platform)) -> dict:
    panel = ctx.load_feature_panel()
    records = ctx.get_scanner_records()
    regime = ctx.get_market_regime(panel)
    port = ctx.portfolio.compute_portfolio_analytics(risk_free_rate_annual=ctx.config.ml.risk_free_rate_annual)
    risk = RiskAnalyzer.analyze_portfolio_risk(port)
    dq = ctx.get_data_quality_payload()
    res = ctx.assistant.answer(
        query=req.query,
        scanner_records=records,
        deep_lookup_fn=lambda sym: ctx.get_stock_deep_analysis(sym, fetch_live_if_missing=False),
        regime=regime,
        portfolio_analytics=port,
        risk_report=risk,
        data_quality=dq,
    )
    return clean_json(res)
