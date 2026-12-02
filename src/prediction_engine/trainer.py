"""Research-grade ML Training, Walk-Forward Evaluation, Calibration & SHAP Engine.

Strictly obeys time-series integrity:
- Never randomly shuffles observations.
- Uses expanding walk-forward validation with embargo >= horizon.
- Selects model family on walk-forward validation (never on holdout test set).
- Calibrates probabilities on out-of-fold predictions.
- Persists versioned model bundles, evaluation metrics, calibration curves,
  feature distributions (for PSI drift monitoring), and SHAP explanations.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler

from src.feature_engineering.engine import MODEL_FEATURE_COLUMNS
from src.prediction_engine.targets import build_horizon_targets, purged_walk_forward_splits
from src.preprocessing.storage import StorageManager
from src.utils.config import AppConfig

logger = logging.getLogger("bharatstock.prediction_engine")

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except Exception:  # noqa: BLE001
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LGBM = True
except Exception:  # noqa: BLE001
    HAS_LGBM = False

try:
    import shap
    HAS_SHAP = True
except Exception:  # noqa: BLE001
    HAS_SHAP = False


def _clip_array(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, -8.0, 8.0)


def _make_classifiers(seed: int = 42, scale_pos_weight: float = 1.0, n_jobs: int = 2) -> dict[str, Any]:
    """Instantiate regularized, class-balanced, laptop-CPU-friendly models."""
    models: dict[str, Any] = {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", RobustScaler()),
            ("clip", FunctionTransformer(_clip_array, validate=False)),
            ("clf", LogisticRegression(C=0.05, max_iter=800, tol=1e-3, class_weight="balanced", random_state=seed)),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("clf", RandomForestClassifier(
                n_estimators=140,
                max_depth=5,
                min_samples_leaf=30,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=n_jobs,
                random_state=seed,
            )),
        ]),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=120,
            max_depth=3,
            learning_rate=0.04,
            min_samples_leaf=35,
            l2_regularization=5.0,
            class_weight="balanced",
            random_state=seed,
        ),
    }
    if HAS_XGB:
        models["xgboost"] = XGBClassifier(
            n_estimators=140,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.75,
            colsample_bytree=0.65,
            reg_lambda=8.0,
            reg_alpha=2.0,
            min_child_weight=25,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            n_jobs=n_jobs,
            random_state=seed,
        )
    if HAS_LGBM:
        models["lightgbm"] = LGBMClassifier(
            n_estimators=140,
            max_depth=3,
            num_leaves=10,
            learning_rate=0.03,
            subsample=0.75,
            colsample_bytree=0.65,
            reg_lambda=8.0,
            min_child_samples=35,
            class_weight="balanced",
            verbose=-1,
            n_jobs=n_jobs,
            random_state=seed,
        )
    return models


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


def _calibration_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> list[dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if mask.sum() > 0:
            bins.append({
                "bin": f"{lo:.2f}-{hi:.2f}",
                "count": int(mask.sum()),
                "mean_pred_prob": round(float(y_prob[mask].mean()), 4),
                "empirical_freq": round(float(y_true[mask].mean()), 4),
            })
    return bins


def _compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    high_conf_threshold: float = 0.58,
) -> dict[str, Any]:
    y_pred = (y_prob >= 0.5).astype(int)
    majority_acc = float(max(y_true.mean(), 1.0 - y_true.mean()))

    hc_mask = (y_prob >= high_conf_threshold) | (y_prob <= (1.0 - high_conf_threshold))
    hc_acc = float(accuracy_score(y_true[hc_mask], y_pred[hc_mask])) if hc_mask.sum() >= 5 else None
    hc_cov = float(hc_mask.mean())

    return {
        "samples": int(len(y_true)),
        "positive_rate": round(float(y_true.mean()), 4),
        "majority_baseline_accuracy": round(majority_acc, 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(_safe_auc(y_true, y_prob), 4),
        "brier_score": round(float(brier_score_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))), 4),
        "high_confidence_threshold": high_conf_threshold,
        "high_confidence_accuracy": round(hc_acc, 4) if hc_acc is not None else None,
        "high_confidence_coverage": round(hc_cov, 4),
        "calibration_bins": _calibration_bins(y_true, y_prob),
    }


def _compute_feature_stats(X: pd.DataFrame) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for col in X.columns:
        s = pd.to_numeric(X[col], errors="coerce").dropna()
        if len(s) < 20:
            continue
        qs = np.quantile(s.to_numpy(), np.linspace(0.0, 1.0, 11))
        stats[col] = {
            "mean": float(s.mean()),
            "std": float(s.std()) if s.std() > 0 else 1.0,
            "median": float(s.median()),
            "quantiles": [float(q) for q in qs],
        }
    return stats


def compute_psi(expected_quantiles: list[float], current_values: np.ndarray) -> float:
    """Population Stability Index (PSI) for feature drift detection."""
    valid = current_values[~np.isnan(current_values)]
    if len(valid) < 5 or len(expected_quantiles) < 3:
        return 0.0
    bins = np.unique(expected_quantiles)
    if len(bins) < 3:
        return 0.0
    bins[0] = -np.inf
    bins[-1] = np.inf
    cur_counts, _ = np.histogram(valid, bins=bins)
    cur_pct = np.clip(cur_counts / max(len(valid), 1), 1e-4, 1.0)
    exp_pct = np.full(len(cur_pct), 1.0 / len(cur_pct))
    psi = float(np.sum((cur_pct - exp_pct) * np.log(cur_pct / exp_pct)))
    return round(max(0.0, psi), 4)


class PlattCalibrator:
    """Safe monotonic logistic probability calibrator that preserves balanced threshold."""

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=2.0, max_iter=500, class_weight="balanced")
        self._fitted = False

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        if len(np.unique(y)) >= 2 and len(y) >= 30:
            clipped = np.clip(probs, 1e-4, 1.0 - 1e-4)
            logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
            lr = LogisticRegression(C=2.0, max_iter=500, class_weight="balanced")
            lr.fit(logits, y)
            slope = float(lr.coef_[0][0])
            cal_p = lr.predict_proba(logits)[:, 1]
            if slope >= 0.25 and float(np.std(cal_p)) >= 0.03:
                self._lr = lr
                self._fitted = True
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        if not self._fitted:
            return np.clip(probs, 0.01, 0.99)
        clipped = np.clip(probs, 1e-4, 1.0 - 1e-4)
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        return self._lr.predict_proba(logits)[:, 1]


class MLTrainingEngine:
    """Trains, benchmarks, calibrates, explains, and versions multi-horizon models."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.storage = StorageManager(config)
        self.models_dir = config.resolve_path(config.paths.models_trained)
        self.meta_dir = config.resolve_path(config.paths.models_metadata)
        self.exp_dir = config.resolve_path(config.paths.models_experiments)
        self.sqlite_path = config.resolve_path(config.paths.sqlite_metadata_path)
        for d in (self.models_dir, self.meta_dir, self.exp_dir):
            d.mkdir(parents=True, exist_ok=True)

    def train_all_horizons(
        self,
        feature_panel: pd.DataFrame,
        benchmark_df: pd.DataFrame | None = None,
        horizons: list[int] | None = None,
    ) -> dict[str, Any]:
        """Train and evaluate separate models for all feasible prediction horizons."""
        if feature_panel.empty:
            raise ValueError("Cannot train ML models: feature panel is empty.")

        target_horizons = horizons or list(self.config.ml.horizons)
        targets_df = build_horizon_targets(
            feature_panel,
            benchmark_df=benchmark_df,
            horizons=target_horizons,
        )
        merged = feature_panel.merge(targets_df, on=["symbol", "date"], how="inner")
        merged["_dt"] = pd.to_datetime(merged["date"])
        merged = merged.sort_values(["_dt", "symbol"]).reset_index(drop=True)

        feature_cols = [c for c in MODEL_FEATURE_COLUMNS if c in merged.columns]
        version_id = datetime.now(timezone.utc).strftime("ml_v%Y%m%dT%H%M%SZ")
        version_dir = self.models_dir / version_id
        version_dir.mkdir(parents=True, exist_ok=True)

        horizon_reports: dict[str, Any] = {}
        trained_horizons: list[int] = []

        for h in target_horizons:
            pos_col = f"target_pos_{h}d"
            out_col = f"target_outperform_{h}d"
            ret_col = f"target_fwd_ret_{h}d"
            vol_col = f"target_fwd_vol_{h}d"
            dd_col = f"target_downside_{h}d"

            valid_mask = merged[pos_col].notna() & merged[ret_col].notna()
            # Also require at least 50% of features present (skip extreme early warm-up)
            feat_present = merged[feature_cols].notna().mean(axis=1) >= 0.45
            sub = merged.loc[valid_mask & feat_present].copy().reset_index(drop=True)

            unique_dates = sub["date"].nunique()
            if len(sub) < 100 or unique_dates < 40:
                logger.warning("Skipping horizon %dd: insufficient labeled samples (%d rows, %d dates).", h, len(sub), unique_dates)
                horizon_reports[str(h)] = {
                    "horizon": h,
                    "status": "skipped_insufficient_data",
                    "rows": int(len(sub)),
                    "unique_dates": int(unique_dates),
                }
                continue

            logger.info("Training horizon %dd (%d rows, %d dates)...", h, len(sub), unique_dates)
            report = self._train_single_horizon(
                sub=sub,
                feature_cols=feature_cols,
                horizon=h,
                pos_col=pos_col,
                out_col=out_col,
                ret_col=ret_col,
                vol_col=vol_col,
                dd_col=dd_col,
                version_id=version_id,
                version_dir=version_dir,
            )
            horizon_reports[str(h)] = report
            trained_horizons.append(h)

        summary = {
            "version_id": version_id,
            "feature_version": "v1.0",
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "feature_count": len(feature_cols),
            "feature_columns": feature_cols,
            "horizons_requested": target_horizons,
            "horizons_trained": trained_horizons,
            "reports": horizon_reports,
        }

        summary_path = self.meta_dir / "latest_training_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        (version_dir / "training_summary.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8"
        )
        return summary

    def _train_single_horizon(
        self,
        sub: pd.DataFrame,
        feature_cols: list[str],
        horizon: int,
        pos_col: str,
        out_col: str,
        ret_col: str,
        vol_col: str,
        dd_col: str,
        version_id: str,
        version_dir: Path,
    ) -> dict[str, Any]:
        seed = self.config.ml.random_seed
        hc_thresh = self.config.ml.high_confidence_threshold

        X = sub[feature_cols].astype(float)
        y_pos = sub[pos_col].astype(int).to_numpy()
        y_ret = sub[ret_col].astype(float).to_numpy()
        has_outperform = sub[out_col].notna().sum() >= 100
        y_out = sub[out_col].fillna(0).astype(int).to_numpy()

        folds, (final_tr_mask, final_te_mask) = purged_walk_forward_splits(
            sub["date"],
            n_splits=self.config.ml.walk_forward_folds,
            embargo_sessions=horizon,
            min_train_dates=self.config.ml.min_train_dates,
            test_fraction=self.config.ml.test_fraction,
        )

        # 1. Benchmark candidate classifiers across walk-forward folds
        pos_cnt = float(np.sum(y_pos[final_tr_mask] == 1))
        neg_cnt = float(np.sum(y_pos[final_tr_mask] == 0))
        spw = neg_cnt / max(pos_cnt, 1.0)
        n_jobs = 4 if len(sub) > 3000 else 1
        candidates = _make_classifiers(seed=seed, scale_pos_weight=spw, n_jobs=n_jobs)
        wf_results: dict[str, dict[str, Any]] = {}
        oof_preds: dict[str, list[np.ndarray]] = {name: [] for name in candidates}
        oof_targets: list[np.ndarray] = []

        for fold_idx, (tr_m, va_m) in enumerate(folds):
            y_va = y_pos[va_m]
            if len(np.unique(y_pos[tr_m])) < 2 or len(np.unique(y_va)) < 2:
                continue
            oof_targets.append(y_va)
            X_tr, X_va = X.iloc[tr_m], X.iloc[va_m]
            y_tr = y_pos[tr_m]

            for name, template in candidates.items():
                from sklearn.base import clone
                clf = clone(template)
                clf.fit(X_tr, y_tr)
                probs = clf.predict_proba(X_va)[:, 1]
                oof_preds[name].append(probs)

        y_oof = np.concatenate(oof_targets) if oof_targets else np.array([], dtype=int)
        model_scores: dict[str, float] = {}
        ensemble_components: list[tuple[str, float]] = []

        for name in candidates:
            if oof_preds[name] and len(y_oof) > 0:
                p_oof = np.concatenate(oof_preds[name])
                metrics = _compute_classification_metrics(y_oof, p_oof, high_conf_threshold=hc_thresh)
                wf_results[name] = metrics
                # Composite selection score: ROC-AUC + 0.5*BalancedAcc - 0.5*Brier
                sel = metrics["roc_auc"] + 0.5 * metrics["balanced_accuracy"] - 0.5 * metrics["brier_score"]
                model_scores[name] = sel
                ensemble_components.append((name, max(0.0, metrics["roc_auc"] - 0.45)))
            else:
                wf_results[name] = {"samples": 0, "roc_auc": 0.5}
                model_scores[name] = 0.0

        # Build calibrated walk-forward ensemble probabilities
        calibrator_pos = PlattCalibrator()
        best_single_name = max(model_scores, key=lambda k: model_scores[k])
        valid_ens = [(n, w) for n, w in ensemble_components if w > 0.01 and oof_preds[n]]
        if len(valid_ens) >= 2:
            total_w = sum(w for _, w in valid_ens)
            weights = {n: w / total_w for n, w in valid_ens}
            p_oof_ens = sum(weights[n] * np.concatenate(oof_preds[n]) for n in weights)
            calibrator_pos.fit(p_oof_ens, y_oof)
            p_oof_cal = calibrator_pos.predict_proba(p_oof_ens)
            ens_metrics = _compute_classification_metrics(y_oof, p_oof_cal, high_conf_threshold=hc_thresh)
            wf_results["calibrated_ensemble"] = ens_metrics
            ens_sel = ens_metrics["roc_auc"] + 0.5 * ens_metrics["balanced_accuracy"] - 0.5 * ens_metrics["brier_score"]
            selected_family = "calibrated_ensemble" if ens_sel >= model_scores[best_single_name] - 0.005 else best_single_name
        else:
            weights = {best_single_name: 1.0}
            if oof_preds[best_single_name] and len(y_oof) > 0:
                calibrator_pos.fit(np.concatenate(oof_preds[best_single_name]), y_oof)
            selected_family = best_single_name

        # 2. Evaluate strictly once on untouched chronological holdout test split
        X_tr_final, X_te_final = X.iloc[final_tr_mask], X.iloc[final_te_mask]
        y_tr_pos, y_te_pos = y_pos[final_tr_mask], y_pos[final_te_mask]

        fitted_pos_models: dict[str, Any] = {}
        active_names = list(weights.keys()) if selected_family == "calibrated_ensemble" else [selected_family]
        for name in active_names:
            from sklearn.base import clone
            m = clone(candidates[name])
            m.fit(X_tr_final, y_tr_pos)
            fitted_pos_models[name] = m

        raw_te_probs = sum(
            (weights[n] if selected_family == "calibrated_ensemble" else 1.0)
            * fitted_pos_models[n].predict_proba(X_te_final)[:, 1]
            for n in active_names
        )
        cal_te_probs = calibrator_pos.predict_proba(raw_te_probs)
        holdout_pos_metrics = _compute_classification_metrics(y_te_pos, cal_te_probs, high_conf_threshold=hc_thresh)

        # Also evaluate benchmark outperformance classifier
        fitted_out_models: dict[str, Any] = {}
        holdout_out_metrics: dict[str, Any] = {"available": False}
        if has_outperform and len(np.unique(y_out[final_tr_mask])) >= 2:
            for name in active_names:
                from sklearn.base import clone
                m = clone(candidates[name])
                m.fit(X_tr_final, y_out[final_tr_mask])
                fitted_out_models[name] = m
            te_out_probs = sum(
                (weights[n] if selected_family == "calibrated_ensemble" else 1.0)
                * fitted_out_models[n].predict_proba(X_te_final)[:, 1]
                for n in active_names
            )
            holdout_out_metrics = _compute_classification_metrics(
                y_out[final_te_mask], te_out_probs, high_conf_threshold=hc_thresh
            )
            holdout_out_metrics["available"] = True

        # 3. Regression models (expected return, volatility, downside risk) + empirical intervals
        reg_ret_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", RobustScaler()),
            ("clip", FunctionTransformer(_clip_array, validate=False)),
            ("reg", Ridge(alpha=25.0, random_state=seed)),
        ])
        reg_ret_hgb = HistGradientBoostingRegressor(
            max_iter=150,
            max_depth=3,
            learning_rate=0.04,
            min_samples_leaf=30,
            l2_regularization=5.0,
            random_state=seed,
        )
        reg_ret_pipe.fit(X_tr_final, y_ret[final_tr_mask])
        reg_ret_hgb.fit(X_tr_final, y_ret[final_tr_mask])

        pred_te_ret = 0.4 * reg_ret_pipe.predict(X_te_final) + 0.6 * reg_ret_hgb.predict(X_te_final)
        y_te_ret = y_ret[final_te_mask]
        residuals = y_te_ret - pred_te_ret
        q10_res = float(np.percentile(residuals, 10))
        q90_res = float(np.percentile(residuals, 90))
        reg_metrics = {
            "mae": round(float(mean_absolute_error(y_te_ret, pred_te_ret)), 5),
            "rmse": round(float(np.sqrt(mean_squared_error(y_te_ret, pred_te_ret))), 5),
            "directional_accuracy": round(float(np.mean((pred_te_ret > 0) == (y_te_ret > 0))), 4),
            "residual_q10": round(q10_res, 4),
            "residual_q90": round(q90_res, 4),
        }

        reg_vol = HistGradientBoostingRegressor(
            max_iter=120, max_depth=3, learning_rate=0.04, min_samples_leaf=30, l2_regularization=5.0, random_state=seed
        )
        vol_tr_mask = final_tr_mask & sub[vol_col].notna().to_numpy()
        if vol_tr_mask.sum() >= 50:
            reg_vol.fit(X.iloc[vol_tr_mask], sub[vol_col].iloc[vol_tr_mask].to_numpy())
        else:
            reg_vol = None

        reg_dd = HistGradientBoostingRegressor(
            max_iter=120, max_depth=3, learning_rate=0.04, min_samples_leaf=30, l2_regularization=5.0, random_state=seed
        )
        dd_tr_mask = final_tr_mask & sub[dd_col].notna().to_numpy()
        if dd_tr_mask.sum() >= 50:
            reg_dd.fit(X.iloc[dd_tr_mask], sub[dd_col].iloc[dd_tr_mask].to_numpy())
        else:
            reg_dd = None

        # 4. Refit final production artifacts on ALL labeled rows up to latest available target
        #    while preserving honest holdout evaluation metrics reported above!
        prod_pos_models: dict[str, Any] = {}
        for name in active_names:
            from sklearn.base import clone
            m = clone(candidates[name])
            m.fit(X, y_pos)
            prod_pos_models[name] = m

        prod_out_models: dict[str, Any] = {}
        if has_outperform and len(np.unique(y_out)) >= 2:
            for name in active_names:
                from sklearn.base import clone
                m = clone(candidates[name])
                m.fit(X, y_out)
                prod_out_models[name] = m

        reg_ret_pipe.fit(X, y_ret)
        reg_ret_hgb.fit(X, y_ret)
        if reg_vol is not None and sub[vol_col].notna().sum() >= 50:
            v_ok = sub[vol_col].notna().to_numpy()
            reg_vol.fit(X.iloc[v_ok], sub[vol_col].iloc[v_ok].to_numpy())
        if reg_dd is not None and sub[dd_col].notna().sum() >= 50:
            d_ok = sub[dd_col].notna().to_numpy()
            reg_dd.fit(X.iloc[d_ok], sub[dd_col].iloc[d_ok].to_numpy())

        global_importance = self._compute_global_importance(prod_pos_models, X, feature_cols)
        feature_stats = _compute_feature_stats(X)

        artifact_path = version_dir / f"horizon_{horizon}d.joblib"
        bundle = {
            "version_id": version_id,
            "horizon": horizon,
            "feature_version": "v1.0",
            "feature_columns": feature_cols,
            "selected_family": selected_family,
            "ensemble_weights": weights if selected_family == "calibrated_ensemble" else {selected_family: 1.0},
            "pos_models": prod_pos_models,
            "out_models": prod_out_models,
            "calibrator_pos": calibrator_pos,
            "reg_ret_ridge": reg_ret_pipe,
            "reg_ret_hgb": reg_ret_hgb,
            "reg_vol": reg_vol,
            "reg_dd": reg_dd,
            "residual_q10": q10_res,
            "residual_q90": q90_res,
            "global_importance": global_importance,
            "feature_stats": feature_stats,
            "train_date_range": [str(sub["date"].min()), str(sub["date"].max())],
            "holdout_date_range": [str(sub.loc[final_te_mask, "date"].min()), str(sub.loc[final_te_mask, "date"].max())],
            "walk_forward_benchmarks": wf_results,
            "holdout_positive_metrics": holdout_pos_metrics,
            "holdout_outperform_metrics": holdout_out_metrics,
            "holdout_regression_metrics": reg_metrics,
        }
        joblib.dump(bundle, artifact_path)

        report = {
            "horizon": horizon,
            "status": "trained",
            "version_id": version_id,
            "selected_family": selected_family,
            "ensemble_weights": bundle["ensemble_weights"],
            "total_labeled_rows": int(len(sub)),
            "train_rows": int(final_tr_mask.sum()),
            "holdout_rows": int(final_te_mask.sum()),
            "train_date_range": bundle["train_date_range"],
            "holdout_date_range": bundle["holdout_date_range"],
            "walk_forward_benchmarks": wf_results,
            "holdout_positive_metrics": holdout_pos_metrics,
            "holdout_outperform_metrics": holdout_out_metrics,
            "holdout_regression_metrics": reg_metrics,
            "top_features": global_importance[:12],
            "artifact_path": str(artifact_path),
        }
        self._register_model_db(report)
        return report

    def _compute_global_importance(
        self,
        models: dict[str, Any],
        X: pd.DataFrame,
        feature_cols: list[str],
    ) -> list[dict[str, Any]]:
        imp_acc = np.zeros(len(feature_cols), dtype=float)
        cnt = 0
        for name, m in models.items():
            est = m.named_steps.get("clf") if hasattr(m, "named_steps") else m
            if hasattr(est, "feature_importances_"):
                vals = np.asarray(est.feature_importances_, dtype=float)
                if vals.sum() > 0:
                    imp_acc += vals / vals.sum()
                    cnt += 1
            elif hasattr(est, "coef_"):
                vals = np.abs(np.asarray(est.coef_, dtype=float).ravel())
                if vals.sum() > 0:
                    imp_acc += vals / vals.sum()
                    cnt += 1
        if cnt == 0:
            # Fallback variance-based or uniform
            imp_acc = np.ones(len(feature_cols), dtype=float) / max(len(feature_cols), 1)
        else:
            imp_acc /= cnt

        ranked = sorted(
            [{"feature": col, "importance": round(float(val), 5)} for col, val in zip(feature_cols, imp_acc)],
            key=lambda x: x["importance"],
            reverse=True,
        )
        return ranked

    def _register_model_db(self, report: dict[str, Any]) -> None:
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(
                "UPDATE model_registry SET is_active = 0 WHERE horizon = ?",
                (report["horizon"],),
            )
            model_id = f"{report['version_id']}_h{report['horizon']}"
            conn.execute(
                """
                INSERT OR REPLACE INTO model_registry
                (model_id, horizon, model_family, feature_version, trained_at, metrics_json, artifact_path, is_active)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    model_id,
                    report["horizon"],
                    report["selected_family"],
                    "v1.0",
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps(report, default=str),
                    report["artifact_path"],
                ),
            )


class PredictionService:
    """Loads active trained models and produces calibrated predictions + SHAP explanations."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.sqlite_path = config.resolve_path(config.paths.sqlite_metadata_path)
        self._bundle_cache: dict[int, dict[str, Any]] = {}
        self._explainer_cache: dict[tuple[int, str], Any] = {}

    def get_active_horizons(self) -> list[int]:
        if not self.sqlite_path.exists():
            return []
        with sqlite3.connect(self.sqlite_path) as conn:
            rows = conn.execute(
                "SELECT horizon FROM model_registry WHERE is_active = 1 ORDER BY horizon"
            ).fetchall()
            return [int(r[0]) for r in rows]

    def load_bundle(self, horizon: int) -> dict[str, Any] | None:
        if horizon in self._bundle_cache:
            return self._bundle_cache[horizon]
        if not self.sqlite_path.exists():
            return None
        with sqlite3.connect(self.sqlite_path) as conn:
            row = conn.execute(
                "SELECT artifact_path FROM model_registry WHERE horizon = ? AND is_active = 1 ORDER BY trained_at DESC LIMIT 1",
                (horizon,),
            ).fetchone()
            if not row:
                return None
            p = Path(row[0])
            if not p.exists():
                return None
            bundle = joblib.load(p)
            self._bundle_cache[horizon] = bundle
            return bundle

    def clear_cache(self) -> None:
        self._bundle_cache.clear()
        self._explainer_cache.clear()

    def predict_row(self, row_df: pd.DataFrame, horizon: int, include_shap: bool = True) -> dict[str, Any]:
        """Generate calibrated prediction, uncertainty interval, and SHAP explanation for latest row."""
        bundle = self.load_bundle(horizon)
        if bundle is None or row_df.empty:
            return {
                "horizon": horizon,
                "available": False,
                "reason": "No trained model available for this horizon.",
            }

        f_cols = bundle["feature_columns"]
        X_row = row_df.tail(1).copy()
        for col in f_cols:
            if col not in X_row.columns:
                X_row[col] = np.nan
        X_in = X_row[f_cols].astype(float)

        weights = bundle["ensemble_weights"]
        raw_prob_pos = sum(
            w * bundle["pos_models"][name].predict_proba(X_in)[:, 1][0]
            for name, w in weights.items()
            if name in bundle["pos_models"]
        )
        prob_pos = float(bundle["calibrator_pos"].predict_proba(np.array([raw_prob_pos]))[0])

        prob_outperform = None
        if bundle.get("out_models"):
            prob_outperform = float(
                sum(
                    w * bundle["out_models"][name].predict_proba(X_in)[:, 1][0]
                    for name, w in weights.items()
                    if name in bundle["out_models"]
                )
            )

        exp_ret = float(
            0.4 * bundle["reg_ret_ridge"].predict(X_in)[0]
            + 0.6 * bundle["reg_ret_hgb"].predict(X_in)[0]
        )
        ci_low = exp_ret + float(bundle["residual_q10"])
        ci_high = exp_ret + float(bundle["residual_q90"])

        pred_vol = float(bundle["reg_vol"].predict(X_in)[0]) if bundle.get("reg_vol") is not None else None
        pred_dd = float(bundle["reg_dd"].predict(X_in)[0]) if bundle.get("reg_dd") is not None else None

        # Model confidence reflects signal separation from 0.5 and holdout reliability, NOT guaranteed profit
        holdout_auc = bundle["holdout_positive_metrics"].get("roc_auc", 0.5)
        signal_strength = abs(prob_pos - 0.5) * 2.0
        model_confidence = round(float(np.clip(0.35 + 0.45 * signal_strength + 0.4 * max(0.0, holdout_auc - 0.5), 0.1, 0.95)), 3)

        top_pos, top_neg = self._explain_instance(bundle, X_in) if include_shap else ([], [])
        feat_coverage = round(float(X_in.notna().mean(axis=1).iloc[0]) * 100.0, 1)

        return {
            "horizon": horizon,
            "available": True,
            "as_of_date": str(row_df.tail(1)["date"].iloc[0]),
            "model_version": bundle["version_id"],
            "model_family": bundle["selected_family"],
            "feature_version": bundle["feature_version"],
            "feature_coverage_pct": feat_coverage,
            "prob_positive_return": round(prob_pos, 4),
            "prob_outperform_nifty50": round(prob_outperform, 4) if prob_outperform is not None else None,
            "expected_return": round(exp_ret, 4),
            "prediction_interval_80": [round(ci_low, 4), round(ci_high, 4)],
            "predicted_volatility": round(max(0.01, pred_vol), 4) if pred_vol is not None else None,
            "downside_risk_estimate": round(min(0.0, pred_dd), 4) if pred_dd is not None else None,
            "model_confidence": model_confidence,
            "holdout_accuracy": bundle["holdout_positive_metrics"].get("accuracy"),
            "holdout_roc_auc": holdout_auc,
            "top_positive_factors": top_pos,
            "top_negative_factors": top_neg,
            "global_feature_importance": bundle["global_importance"][:10],
            "limitations": (
                "Statistical estimate from historical market/technical/quantitative features; "
                "does not incorporate unscheduled future macro shocks or unparsed qualitative filings."
            ),
        }

    def predict_all_horizons(self, row_df: pd.DataFrame, include_shap: bool = True) -> dict[str, Any]:
        horizons = self.get_active_horizons()
        out = {}
        for h in horizons:
            out[str(h)] = self.predict_row(row_df, h, include_shap=include_shap)
        return out

    def _explain_instance(
        self,
        bundle: dict[str, Any],
        X_in: pd.DataFrame,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Compute local feature contributions via SHAP TreeExplainer (with z-score fallback)."""
        import warnings

        f_cols = bundle["feature_columns"]
        contribs: dict[str, float] | None = None
        horizon = int(bundle.get("horizon", 0))

        if HAS_SHAP:
            for tree_name in ("xgboost", "lightgbm", "hist_gradient_boosting"):
                if tree_name in bundle["pos_models"]:
                    try:
                        cache_key = (horizon, tree_name)
                        explainer = self._explainer_cache.get(cache_key)
                        if explainer is None:
                            explainer = shap.TreeExplainer(bundle["pos_models"][tree_name])
                            self._explainer_cache[cache_key] = explainer
                        with warnings.catch_warnings():
                            warnings.filterwarnings(
                                "ignore",
                                message="LightGBM binary classifier with TreeExplainer shap values output has changed.*",
                                category=UserWarning,
                            )
                            sv = explainer.shap_values(X_in)
                        if isinstance(sv, list):
                            vals = np.asarray(sv[1] if len(sv) > 1 else sv[0], dtype=float).ravel()
                        elif getattr(sv, "ndim", 1) == 3:
                            vals = np.asarray(sv[0, :, 1], dtype=float).ravel()
                        else:
                            vals = np.asarray(sv, dtype=float).ravel()
                        if len(vals) == len(f_cols):
                            contribs = {c: float(v) for c, v in zip(f_cols, vals)}
                            break
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("SHAP TreeExplainer fallback for %s: %s", tree_name, exc)

        if contribs is None:
            # Deterministic z-score * global_importance signed attribution fallback
            imp_map = {item["feature"]: item["importance"] for item in bundle["global_importance"]}
            stats = bundle.get("feature_stats", {})
            contribs = {}
            for col in f_cols:
                val = X_in[col].iloc[0]
                if pd.isna(val) or col not in stats:
                    continue
                z = (float(val) - stats[col]["mean"]) / max(stats[col]["std"], 1e-6)
                contribs[col] = float(np.clip(z, -3.0, 3.0) * imp_map.get(col, 0.01))

        items = [
            {
                "feature": k,
                "contribution": round(v, 5),
                "value": round(float(X_in[k].iloc[0]), 4) if pd.notna(X_in[k].iloc[0]) else None,
            }
            for k, v in contribs.items()
        ]
        pos = sorted([i for i in items if i["contribution"] > 0], key=lambda x: x["contribution"], reverse=True)[:5]
        neg = sorted([i for i in items if i["contribution"] < 0], key=lambda x: x["contribution"])[:5]
        return pos, neg

    def get_model_performance_report(self, latest_panel: pd.DataFrame | None = None) -> dict[str, Any]:
        """Return active model metrics, calibration curves, and live feature drift (PSI)."""
        if not self.sqlite_path.exists():
            return {"models": [], "drift": []}

        with sqlite3.connect(self.sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM model_registry ORDER BY trained_at DESC"
            ).fetchall()

        models = []
        drift_summary: list[dict[str, Any]] = []
        for r in rows:
            rec = dict(r)
            rec["metrics"] = json.loads(rec.pop("metrics_json"))
            models.append(rec)

        if latest_panel is not None and not latest_panel.empty:
            active_h = self.get_active_horizons()
            if active_h:
                bundle = self.load_bundle(active_h[0])
                if bundle and bundle.get("feature_stats"):
                    latest_slice = latest_panel.sort_values("date").groupby("symbol").tail(20)
                    for item in bundle["global_importance"][:12]:
                        col = item["feature"]
                        if col in latest_slice.columns and col in bundle["feature_stats"]:
                            psi = compute_psi(
                                bundle["feature_stats"][col]["quantiles"],
                                pd.to_numeric(latest_slice[col], errors="coerce").to_numpy(dtype=float),
                            )
                            drift_summary.append({
                                "feature": col,
                                "psi": psi,
                                "status": "high_drift" if psi >= 0.25 else ("moderate_drift" if psi >= 0.10 else "stable"),
                            })

        return {"models": models, "drift": drift_summary}
