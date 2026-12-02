"""Leak-free forward target construction and purged chronological splits.

Labels are built strictly separately from input features and grouped by symbol
so forward returns never cross symbol boundaries. Chronological walk-forward
splits enforce an embargo gap >= horizon trading sessions between train and
validation/test dates to prevent overlapping-window target leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_horizon_targets(
    panel_df: pd.DataFrame,
    benchmark_df: pd.DataFrame | None = None,
    horizons: tuple[int, ...] | list[int] = (5, 20, 60, 120, 252),
) -> pd.DataFrame:
    """Construct separate forward targets for each prediction horizon without altering features."""
    if panel_df.empty:
        return pd.DataFrame()

    df = panel_df[["symbol", "date", "adjusted_close"]].copy()
    df["_dt"] = pd.to_datetime(df["date"])
    df = df.sort_values(["symbol", "_dt"]).reset_index(drop=True)
    df["adjusted_close"] = pd.to_numeric(df["adjusted_close"], errors="coerce")

    bench_lookup: pd.DataFrame | None = None
    if benchmark_df is not None and not benchmark_df.empty:
        b = benchmark_df[["date", "adjusted_close"]].copy()
        b["_bdt"] = pd.to_datetime(b["date"])
        b = b.sort_values("_bdt").drop_duplicates(subset=["date"]).reset_index(drop=True)
        b["bench_close"] = pd.to_numeric(b["adjusted_close"], errors="coerce")
        for h in horizons:
            b[f"bench_fwd_ret_{h}d"] = b["bench_close"].shift(-h) / b["bench_close"] - 1.0
        bench_lookup = b[["date"] + [f"bench_fwd_ret_{h}d" for h in horizons]]

    if bench_lookup is not None:
        df = df.merge(bench_lookup, on="date", how="left")

    # Compute per-symbol forward targets strictly within each symbol group
    for h in horizons:
        grp_close = df.groupby("symbol", sort=False)["adjusted_close"]
        fwd_ret = grp_close.shift(-h) / df["adjusted_close"] - 1.0
        df[f"target_fwd_ret_{h}d"] = fwd_ret
        df[f"target_pos_{h}d"] = np.where(fwd_ret.notna(), (fwd_ret > 0.0).astype(float), np.nan)

        b_col = f"bench_fwd_ret_{h}d"
        if b_col in df.columns:
            excess = fwd_ret - df[b_col]
            df[f"target_excess_ret_{h}d"] = excess
            df[f"target_outperform_{h}d"] = np.where(excess.notna(), (excess > 0.0).astype(float), np.nan)
        else:
            df[f"target_excess_ret_{h}d"] = np.nan
            df[f"target_outperform_{h}d"] = np.nan

        # Forward realized volatility & downside risk over (t+1 .. t+h)
        # Daily return at t+1 is close(t+1)/close(t) - 1; shift(-1) aligns t+1 onto row t
        next_daily_ret = grp_close.pct_change(1).groupby(df["symbol"], sort=False).shift(-1)
        fwd_vol = (
            next_daily_ret.groupby(df["symbol"], sort=False)
            .transform(lambda s: s.iloc[::-1].rolling(h, min_periods=max(3, h // 2)).std().iloc[::-1])
            * np.sqrt(252.0)
        )
        # Forward worst drawdown / minimum cumulative return inside [t+1, t+h]
        fwd_min_close = (
            grp_close.shift(-1)
            .groupby(df["symbol"], sort=False)
            .transform(lambda s: s.iloc[::-1].rolling(h, min_periods=max(3, h // 2)).min().iloc[::-1])
        )
        fwd_downside = fwd_min_close / df["adjusted_close"] - 1.0
        df[f"target_fwd_vol_{h}d"] = np.where(fwd_ret.notna(), fwd_vol, np.nan)
        df[f"target_downside_{h}d"] = np.where(fwd_ret.notna(), fwd_downside, np.nan)

    return df.drop(columns=["_dt", "adjusted_close"] + [f"bench_fwd_ret_{h}d" for h in horizons if f"bench_fwd_ret_{h}d" in df.columns])


def purged_walk_forward_splits(
    dates: pd.Series,
    n_splits: int = 4,
    embargo_sessions: int = 5,
    min_train_dates: int = 120,
    test_fraction: float = 0.2,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], tuple[np.ndarray, np.ndarray]]:
    """Create strictly chronological purged walk-forward folds + final holdout test split.

    Unique sorted trading dates are partitioned chronologically:
    - First `(1 - test_fraction)` of dates -> expanding walk-forward train/val folds
      with an embargo gap of `embargo_sessions` unique trading dates before each val fold.
    - Final `test_fraction` of dates (after an embargo gap) -> untouched chronological holdout test set.
    """
    unique_dates = np.array(sorted(pd.Series(dates).dropna().unique()))
    n_dates = len(unique_dates)
    if n_dates < 40:
        raise ValueError(f"Insufficient unique trading dates ({n_dates}) for chronological splitting.")

    holdout_count = max(10, int(round(n_dates * test_fraction)))
    dev_end_idx = max(20, n_dates - holdout_count - embargo_sessions)
    test_start_idx = min(n_dates - 5, dev_end_idx + embargo_sessions)

    dev_dates = unique_dates[:dev_end_idx]
    test_dates = unique_dates[test_start_idx:]

    date_arr = pd.Series(dates).to_numpy()
    final_train_mask = np.isin(date_arr, dev_dates)
    final_test_mask = np.isin(date_arr, test_dates)

    # Expanding walk-forward folds inside dev_dates
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    effective_min_train = min(min_train_dates, max(20, len(dev_dates) // 2))
    usable = len(dev_dates) - effective_min_train - embargo_sessions
    if usable >= max(10, n_splits * 4):
        val_block = max(5, usable // n_splits)
        for fold_idx in range(n_splits):
            val_start = effective_min_train + embargo_sessions + fold_idx * val_block
            val_end = min(len(dev_dates), val_start + val_block)
            train_end = val_start - embargo_sessions
            if train_end < 15 or val_end <= val_start:
                continue
            tr_dates = dev_dates[:train_end]
            va_dates = dev_dates[val_start:val_end]
            tr_mask = np.isin(date_arr, tr_dates)
            va_mask = np.isin(date_arr, va_dates)
            if tr_mask.sum() >= 30 and va_mask.sum() >= 10:
                folds.append((tr_mask, va_mask))

    if not folds:
        # Fallback single chronological 75/25 split inside dev_dates with embargo
        cut = max(15, int(len(dev_dates) * 0.7))
        va_start = min(len(dev_dates) - 5, cut + embargo_sessions)
        if va_start < len(dev_dates):
            folds.append(
                (np.isin(date_arr, dev_dates[:cut]), np.isin(date_arr, dev_dates[va_start:]))
            )

    return folds, (final_train_mask, final_test_mask)
