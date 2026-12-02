"""Tests for ML targets, purged chronological splits, training, predictions, recommendations, and scanner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering.engine import FeatureEngine
from src.prediction_engine.targets import build_horizon_targets, purged_walk_forward_splits
from src.prediction_engine.trainer import MLTrainingEngine, PredictionService
from src.recommendation_engine.recommender import RecommendationEngine
from src.recommendation_engine.scanner import StockScanner
from src.utils.config import load_config


def _make_panel_data(tmp_path: Path, n_days: int = 240) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2025-01-01", periods=n_days).strftime("%Y-%m-%d")

    def _series(sym: str, drift: float) -> pd.DataFrame:
        rets = rng.normal(drift, 0.014, size=n_days)
        close = 500.0 * np.cumprod(1.0 + rets)
        return pd.DataFrame({
            "symbol": sym,
            "exchange": "NSE",
            "date": dates,
            "open": close * 0.998,
            "high": close * 1.01,
            "low": close * 0.99,
            "unadjusted_close": close,
            "adjusted_close": close,
            "adjustment_factor": 1.0,
            "volume": rng.integers(50_000, 500_000, size=n_days).astype(float),
        })

    bench = _series("^NSEI", 0.0003)
    frames = {
        "SYM_A": _series("SYM_A", 0.0008),
        "SYM_B": _series("SYM_B", 0.0002),
        "SYM_C": _series("SYM_C", -0.0001),
    }
    cfg = load_config(project_root=tmp_path)
    fe = FeatureEngine(cfg)
    panel, _ = fe.build_universe_features(frames, benchmark_df=bench, save_parquet=True)
    return panel, bench


def test_purged_chronological_splits_and_target_isolation(tmp_path: Path) -> None:
    panel, bench = _make_panel_data(tmp_path, n_days=180)
    targets = build_horizon_targets(panel, benchmark_df=bench, horizons=[5, 20])
    merged = panel.merge(targets, on=["symbol", "date"], how="inner")

    # Last 5 rows per symbol must have NaN target_fwd_ret_5d (no cross-symbol bleed!)
    for sym, grp in merged.groupby("symbol"):
        grp = grp.sort_values("date")
        assert grp["target_fwd_ret_5d"].iloc[-5:].isna().all()

    folds, (tr_m, te_m) = purged_walk_forward_splits(
        merged["date"], n_splits=3, embargo_sessions=5, min_train_dates=40, test_fraction=0.2
    )
    assert len(folds) >= 1
    for f_tr, f_va in folds:
        assert merged.loc[f_tr, "date"].max() < merged.loc[f_va, "date"].min()
    assert merged.loc[tr_m, "date"].max() < merged.loc[te_m, "date"].min()


def test_ml_training_prediction_and_recommendation_gates(tmp_path: Path) -> None:
    panel, bench = _make_panel_data(tmp_path, n_days=220)
    cfg = load_config(project_root=tmp_path)
    cfg.ml.min_train_dates = 60
    trainer = MLTrainingEngine(cfg)
    summary = trainer.train_all_horizons(panel, benchmark_df=bench, horizons=[5, 20])

    assert 5 in summary["horizons_trained"]
    assert 20 in summary["horizons_trained"]

    pred_svc = PredictionService(cfg)
    sym_df = panel[panel["symbol"] == "SYM_A"].sort_values("date")
    pred = pred_svc.predict_row(sym_df, horizon=5)
    assert pred["available"] is True
    assert 0.0 <= pred["prob_positive_return"] <= 1.0
    assert len(pred["prediction_interval_80"]) == 2
    assert pred["prediction_interval_80"][0] <= pred["prediction_interval_80"][1]

    # Mandatory data quality gate must block BUY CANDIDATE
    rec_engine = RecommendationEngine(cfg)
    blocked = rec_engine.evaluate_stock(
        symbol="SYM_A",
        company_name="Sym A Ltd",
        as_of_date="2025-11-01",
        current_price=600.0,
        adjusted_close=600.0,
        data_quality_passed=False,
        is_stale=False,
        fundamental={"scores": {"fundamental_score": 90.0}},
        technical={"technical_score": 90.0},
        quantitative={"quantitative_score": 90.0},
        ml_prediction=pred,
    )
    assert blocked["recommendation"] != "BUY CANDIDATE"

    # Scanner filtering & CSV export
    recs = [
        {"symbol": "SYM_A", "overall_research_score": 72.0, "recommendation": "BUY CANDIDATE", "sector": "IT"},
        {"symbol": "SYM_B", "overall_research_score": 48.0, "recommendation": "WATCHLIST", "sector": "Banking"},
    ]
    out = StockScanner.filter_and_sort(recs, recommendation="BUY CANDIDATE")
    assert out["total"] == 1
    assert out["items"][0]["symbol"] == "SYM_A"
    csv_text = StockScanner.to_csv(out["items"])
    assert "SYM_A" in csv_text
