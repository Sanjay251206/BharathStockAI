"""Market data validation engine for BharatStock AI.

Performs deterministic, non-destructive quality checks without ever fabricating
missing values or silently modifying raw market prices.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd

from src.data_ingestion.schemas import AdjustmentMethod
from src.utils.config import ValidationSettings


@dataclass
class ValidationIssue:
    """Single validation finding for a symbol or dataset."""

    symbol: str
    severity: str  # "error" | "warning"
    check_name: str
    message: str
    affected_count: int = 0
    sample_dates: list[str] = field(default_factory=list)


@dataclass
class SymbolValidationSummary:
    """Per-symbol quality summary produced by DataValidator."""

    symbol: str
    source: str
    is_official_source: bool
    row_count: int
    min_date: str | None
    max_date: str | None
    duplicate_dates: int
    missing_ohlc_rows: int
    missing_volume_rows: int
    missing_delivery_rows: int
    non_positive_price_rows: int
    ohlc_inconsistent_rows: int
    negative_volume_rows: int
    future_date_rows: int
    unexplained_jump_rows: int
    max_calendar_gap_days: int
    calendar_gap_warnings: int
    mixed_adjustment_detected: bool
    days_since_last_bar: int | None
    is_stale: bool
    passed: bool
    issues: list[ValidationIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["issues"] = [asdict(i) for i in self.issues]
        return payload


class DataValidator:
    """Runs schema, integrity, temporal, and governance checks on market OHLCV data."""

    REQUIRED_COLUMNS = (
        "symbol",
        "date",
        "open",
        "high",
        "low",
        "unadjusted_close",
        "adjusted_close",
        "volume",
        "source",
        "retrieval_timestamp",
        "effective_date",
        "data_frequency",
        "units",
        "missing_data_status",
        "adjustment_method",
    )

    def __init__(self, settings: ValidationSettings) -> None:
        self.settings = settings

    def validate_symbol(
        self,
        df: pd.DataFrame,
        symbol: str,
        actions_df: pd.DataFrame | None = None,
        reference_date: date | None = None,
    ) -> SymbolValidationSummary:
        """Validate a single symbol's processed OHLCV DataFrame."""
        issues: list[ValidationIssue] = []
        today = reference_date or datetime.now(timezone.utc).date()

        if df is None or df.empty:
            issues.append(
                ValidationIssue(
                    symbol=symbol,
                    severity="error",
                    check_name="non_empty_dataset",
                    message="No market data rows available for symbol.",
                    affected_count=0,
                )
            )
            return SymbolValidationSummary(
                symbol=symbol,
                source="unavailable",
                is_official_source=False,
                row_count=0,
                min_date=None,
                max_date=None,
                duplicate_dates=0,
                missing_ohlc_rows=0,
                missing_volume_rows=0,
                missing_delivery_rows=0,
                non_positive_price_rows=0,
                ohlc_inconsistent_rows=0,
                negative_volume_rows=0,
                future_date_rows=0,
                unexplained_jump_rows=0,
                max_calendar_gap_days=0,
                calendar_gap_warnings=0,
                mixed_adjustment_detected=False,
                days_since_last_bar=None,
                is_stale=True,
                passed=False,
                issues=issues,
            )

        missing_cols = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            issues.append(
                ValidationIssue(
                    symbol=symbol,
                    severity="error",
                    check_name="required_columns",
                    message=f"Missing required columns: {missing_cols}",
                    affected_count=len(missing_cols),
                )
            )

        work = df.copy()
        work["date_dt"] = pd.to_datetime(work["date"], errors="coerce")
        work = work.sort_values("date_dt").reset_index(drop=True)

        source = str(work["source"].iloc[0]) if "source" in work.columns else "unknown"
        is_official = bool(work["is_official_source"].iloc[0]) if "is_official_source" in work.columns else False

        dup_mask = work.duplicated(subset=["date"], keep=False)
        duplicate_dates = int(dup_mask.sum())
        if duplicate_dates > 0:
            issues.append(
                ValidationIssue(
                    symbol=symbol,
                    severity="error",
                    check_name="duplicate_dates",
                    message="Duplicate trading dates detected.",
                    affected_count=duplicate_dates,
                    sample_dates=work.loc[dup_mask, "date"].astype(str).head(5).tolist(),
                )
            )

        price_cols = [c for c in ("open", "high", "low", "unadjusted_close", "adjusted_close") if c in work.columns]
        missing_ohlc_mask = work[price_cols].isna().any(axis=1)
        missing_ohlc_rows = int(missing_ohlc_mask.sum())
        if missing_ohlc_rows > 0:
            issues.append(
                ValidationIssue(
                    symbol=symbol,
                    severity="warning",
                    check_name="missing_ohlc",
                    message="Rows with missing OHLC price values found.",
                    affected_count=missing_ohlc_rows,
                    sample_dates=work.loc[missing_ohlc_mask, "date"].astype(str).head(5).tolist(),
                )
            )

        missing_volume_rows = int(work["volume"].isna().sum()) if "volume" in work.columns else len(work)
        missing_delivery_rows = (
            int(work["delivery_qty"].isna().sum()) if "delivery_qty" in work.columns else len(work)
        )

        non_pos_mask = pd.Series(False, index=work.index)
        if self.settings.require_positive_prices and price_cols:
            non_pos_mask = (work[price_cols] <= 0).any(axis=1)
        non_positive_price_rows = int(non_pos_mask.sum())
        if non_positive_price_rows > 0:
            issues.append(
                ValidationIssue(
                    symbol=symbol,
                    severity="error",
                    check_name="positive_prices",
                    message="Non-positive price values detected.",
                    affected_count=non_positive_price_rows,
                    sample_dates=work.loc[non_pos_mask, "date"].astype(str).head(5).tolist(),
                )
            )

        ohlc_bad_mask = pd.Series(False, index=work.index)
        if self.settings.require_ohlc_consistency and all(
            c in work.columns for c in ("open", "high", "low", "unadjusted_close")
        ):
            valid_ohlc = work[["open", "high", "low", "unadjusted_close"]].notna().all(axis=1)
            row_max = work[["open", "unadjusted_close"]].max(axis=1)
            row_min = work[["open", "unadjusted_close"]].min(axis=1)
            # Tolerate tiny floating-point rounding differences (1e-6)
            ohlc_bad_mask = valid_ohlc & (
                (work["high"] + 1e-6 < row_max)
                | (work["low"] - 1e-6 > row_min)
                | (work["low"] - 1e-6 > work["high"])
            )
        ohlc_inconsistent_rows = int(ohlc_bad_mask.sum())
        if ohlc_inconsistent_rows > 0:
            issues.append(
                ValidationIssue(
                    symbol=symbol,
                    severity="error",
                    check_name="ohlc_consistency",
                    message="OHLC inequality violated (low <= open/close <= high).",
                    affected_count=ohlc_inconsistent_rows,
                    sample_dates=work.loc[ohlc_bad_mask, "date"].astype(str).head(5).tolist(),
                )
            )

        neg_vol_mask = (work["volume"] < 0).fillna(False) if "volume" in work.columns else pd.Series(False, index=work.index)
        negative_volume_rows = int(neg_vol_mask.sum())
        if negative_volume_rows > 0:
            issues.append(
                ValidationIssue(
                    symbol=symbol,
                    severity="error",
                    check_name="non_negative_volume",
                    message="Negative volume rows detected.",
                    affected_count=negative_volume_rows,
                    sample_dates=work.loc[neg_vol_mask, "date"].astype(str).head(5).tolist(),
                )
            )

        future_mask = pd.Series(False, index=work.index)
        if self.settings.forbid_future_dates:
            future_mask = work["date_dt"].dt.date > today
        future_date_rows = int(future_mask.sum())
        if future_date_rows > 0:
            issues.append(
                ValidationIssue(
                    symbol=symbol,
                    severity="error",
                    check_name="no_future_dates",
                    message=f"Future trading dates (> {today.isoformat()}) detected.",
                    affected_count=future_date_rows,
                    sample_dates=work.loc[future_mask, "date"].astype(str).head(5).tolist(),
                )
            )

        mixed_adjustment_detected = False
        if self.settings.forbid_mixed_adjustment and "adjustment_method" in work.columns:
            unique_methods = {str(m) for m in work["adjustment_method"].dropna().unique()}
            if len(unique_methods) > 1:
                mixed_adjustment_detected = True
                issues.append(
                    ValidationIssue(
                        symbol=symbol,
                        severity="error",
                        check_name="consistent_adjustment_method",
                        message=f"Mixed adjustment_method values in single symbol dataset: {sorted(unique_methods)}",
                        affected_count=len(work),
                    )
                )
            elif AdjustmentMethod.NOT_APPLICABLE.value in unique_methods:
                mixed_adjustment_detected = True
                issues.append(
                    ValidationIssue(
                        symbol=symbol,
                        severity="error",
                        check_name="explicit_adjustment_method",
                        message="Price rows must not carry adjustment_method='not_applicable'.",
                        affected_count=len(work),
                    )
                )

        # Calendar gap checks (weekdays/holidays: > max_trading_gap_days_warning calendar days triggers warning)
        diffs = work["date_dt"].diff().dt.days.dropna()
        max_gap = int(diffs.max()) if not diffs.empty else 0
        gap_mask = diffs > self.settings.max_trading_gap_days_warning
        calendar_gap_warnings = int(gap_mask.sum())
        if calendar_gap_warnings > 0:
            gap_indices = diffs[gap_mask].index
            issues.append(
                ValidationIssue(
                    symbol=symbol,
                    severity="warning",
                    check_name="calendar_gaps",
                    message=(
                        f"Found {calendar_gap_warnings} gaps exceeding "
                        f"{self.settings.max_trading_gap_days_warning} calendar days (max={max_gap}d)."
                    ),
                    affected_count=calendar_gap_warnings,
                    sample_dates=work.loc[gap_indices, "date"].astype(str).head(5).tolist(),
                )
            )

        # Extreme single-day price move check on adjusted_close (or unadjusted if needed)
        jump_count = 0
        if "adjusted_close" in work.columns and len(work) > 1:
            ca_dates: set[str] = set()
            if actions_df is not None and not actions_df.empty and "ex_date" in actions_df.columns:
                ca_dates = set(actions_df["ex_date"].astype(str))
            pct = work["adjusted_close"].pct_change().abs()
            jump_mask = (pct > self.settings.max_single_day_abs_return_without_ca) & (
                ~work["date"].astype(str).isin(ca_dates)
            )
            jump_count = int(jump_mask.sum())
            if jump_count > 0:
                issues.append(
                    ValidationIssue(
                        symbol=symbol,
                        severity="warning",
                        check_name="extreme_price_jump",
                        message=(
                            f"Detected {jump_count} daily return(s) > "
                            f"{self.settings.max_single_day_abs_return_without_ca:.0%} without matching corporate action."
                        ),
                        affected_count=jump_count,
                        sample_dates=work.loc[jump_mask, "date"].astype(str).head(5).tolist(),
                    )
                )

        min_dt = work["date_dt"].min()
        max_dt = work["date_dt"].max()
        days_since = int((today - max_dt.date()).days) if pd.notna(max_dt) else None
        is_stale = days_since is None or days_since > self.settings.stale_data_threshold_days
        if is_stale:
            issues.append(
                ValidationIssue(
                    symbol=symbol,
                    severity="warning",
                    check_name="data_freshness",
                    message=(
                        f"Latest bar ({max_dt.strftime('%Y-%m-%d') if pd.notna(max_dt) else 'None'}) is "
                        f"{days_since} days old (threshold={self.settings.stale_data_threshold_days}d)."
                    ),
                    affected_count=1,
                )
            )

        has_error = any(issue.severity == "error" for issue in issues)
        return SymbolValidationSummary(
            symbol=symbol,
            source=source,
            is_official_source=is_official,
            row_count=len(work),
            min_date=min_dt.strftime("%Y-%m-%d") if pd.notna(min_dt) else None,
            max_date=max_dt.strftime("%Y-%m-%d") if pd.notna(max_dt) else None,
            duplicate_dates=duplicate_dates,
            missing_ohlc_rows=missing_ohlc_rows,
            missing_volume_rows=missing_volume_rows,
            missing_delivery_rows=missing_delivery_rows,
            non_positive_price_rows=non_positive_price_rows,
            ohlc_inconsistent_rows=ohlc_inconsistent_rows,
            negative_volume_rows=negative_volume_rows,
            future_date_rows=future_date_rows,
            unexplained_jump_rows=jump_count,
            max_calendar_gap_days=max_gap,
            calendar_gap_warnings=calendar_gap_warnings,
            mixed_adjustment_detected=mixed_adjustment_detected,
            days_since_last_bar=days_since,
            is_stale=is_stale,
            passed=not has_error,
            issues=issues,
        )
