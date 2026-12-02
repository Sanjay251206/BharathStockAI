"""Corporate action ingestion and explicit price-adjustment processor.

Strict governance guarantees:
1. Raw unadjusted exchange prices are NEVER overwritten.
2. Adjustments are applied deterministically backwards from ex-dates and
   stored alongside unadjusted_close with explicit adjustment_factor and
   adjustment_method metadata.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd

from src.data_ingestion.nse_client import NSEClient, NSEClientError
from src.data_ingestion.schemas import AdjustmentMethod, DataSource
from src.utils.config import AppConfig

logger = logging.getLogger("bharatstock.data_ingestion.corporate_actions")


def parse_split_ratio(subject: str) -> float | None:
    """Extract split factor (new_shares / old_shares) from NSE corporate action text.

    Example: 'Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share'
    returns 5.0 (prices before ex-date are divided by 5.0).
    """
    text = subject.lower()
    match = re.search(
        r"from\s+(?:rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*/?-?.*?\bto\b\s+(?:rs\.?|inr)?\s*(\d+(?:\.\d+)?)",
        text,
    )
    if match:
        old_fv = float(match.group(1))
        new_fv = float(match.group(2))
        if old_fv > 0 and new_fv > 0 and old_fv != new_fv:
            return old_fv / new_fv
    return None


def parse_bonus_ratio(subject: str) -> float | None:
    """Extract bonus adjustment multiplier from NSE subject text (e.g., 'Bonus 1:1' -> 2.0)."""
    match = re.search(r"bonus\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", subject.lower())
    if match:
        new_shares = float(match.group(1))
        existing_shares = float(match.group(2))
        if existing_shares > 0 and new_shares > 0:
            return (existing_shares + new_shares) / existing_shares
    return None


def normalize_nse_corporate_actions(
    raw_records: list[dict[str, Any]],
    symbol: str,
    retrieval_timestamp: str,
) -> pd.DataFrame:
    """Normalize NSE corporate actions JSON records into a structured table."""
    rows: list[dict[str, Any]] = []
    for rec in raw_records:
        ex_date_raw = rec.get("exDate") or rec.get("ex_date")
        ex_dt = pd.to_datetime(ex_date_raw, errors="coerce")
        if pd.isna(ex_dt):
            continue
        subject = str(rec.get("subject", "")).strip()
        subj_lower = subject.lower()
        split_factor = parse_split_ratio(subject) if "split" in subj_lower or "sub-division" in subj_lower else None
        bonus_factor = parse_bonus_ratio(subject) if "bonus" in subj_lower else None

        action_type = "other"
        factor = 1.0
        if split_factor is not None:
            action_type = "split"
            factor = split_factor
        elif bonus_factor is not None:
            action_type = "bonus"
            factor = bonus_factor
        elif "dividend" in subj_lower:
            action_type = "dividend"

        rows.append(
            {
                "symbol": symbol.upper(),
                "ex_date": ex_dt.strftime("%Y-%m-%d"),
                "action_type": action_type,
                "subject": subject,
                "price_divisor_factor": float(factor),
                "source": DataSource.NSE_OFFICIAL_CORP_ACTIONS.value,
                "retrieval_timestamp": retrieval_timestamp,
                "effective_date": ex_dt.strftime("%Y-%m-%d"),
                "publication_timestamp": str(rec.get("recordDate") or ex_dt.strftime("%Y-%m-%d")),
                "data_frequency": "corporate_action",
                "units": "ratio",
            }
        )

    columns = [
        "symbol",
        "ex_date",
        "action_type",
        "subject",
        "price_divisor_factor",
        "source",
        "retrieval_timestamp",
        "effective_date",
        "publication_timestamp",
        "data_frequency",
        "units",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows).drop_duplicates(subset=["symbol", "ex_date", "action_type", "subject"]).sort_values(
        "ex_date"
    ).reset_index(drop=True)


def apply_corporate_action_adjustments(
    ohlcv_df: pd.DataFrame,
    actions_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Produce processed OHLCV with explicit unadjusted_close, adjusted_close, and adjustment_factor.

    If the raw source already provided an explicit `source_adjusted_close` (e.g.
    yfinance `Adj Close`), we preserve it ONLY in `adjusted_close` while keeping
    raw `close` untouched in `unadjusted_close` and tagging `adjustment_method`
    explicitly. If corporate-action factors are supplied, they are applied
    backward to `unadjusted_close`.
    """
    df = ohlcv_df.copy()
    if df.empty:
        return df

    df["date_dt"] = pd.to_datetime(df["date"])
    df = df.sort_values("date_dt").reset_index(drop=True)
    df["unadjusted_close"] = pd.to_numeric(df["close"], errors="coerce")

    has_source_adj = (
        "source_adjusted_close" in df.columns and df["source_adjusted_close"].notna().any()
    )

    if actions_df is not None and not actions_df.empty:
        ca = actions_df[actions_df["price_divisor_factor"].fillna(1.0) != 1.0].copy()
        factors = pd.Series(1.0, index=df.index, dtype="float64")
        if not ca.empty:
            ca["ex_dt"] = pd.to_datetime(ca["ex_date"])
            for _, row in ca.iterrows():
                mask = df["date_dt"] < row["ex_dt"]
                factors.loc[mask] = factors.loc[mask] / float(row["price_divisor_factor"])
            df["adjustment_factor"] = factors
            df["adjusted_close"] = df["unadjusted_close"] * df["adjustment_factor"]
            df["adjustment_method"] = AdjustmentMethod.CORPORATE_ACTION_ADJUSTED.value
        elif has_source_adj:
            df["adjusted_close"] = pd.to_numeric(df["source_adjusted_close"], errors="coerce")
            df["adjustment_factor"] = (df["adjusted_close"] / df["unadjusted_close"]).replace(
                [float("inf"), float("-inf")], pd.NA
            )
            df["adjustment_method"] = AdjustmentMethod.SPLIT_AND_DIVIDEND_ADJUSTED.value
        else:
            df["adjustment_factor"] = 1.0
            df["adjusted_close"] = df["unadjusted_close"]
            df["adjustment_method"] = AdjustmentMethod.UNADJUSTED.value
    elif has_source_adj:
        df["adjusted_close"] = pd.to_numeric(df["source_adjusted_close"], errors="coerce")
        df["adjustment_factor"] = (df["adjusted_close"] / df["unadjusted_close"]).replace(
            [float("inf"), float("-inf")], pd.NA
        )
        df["adjustment_method"] = AdjustmentMethod.SPLIT_AND_DIVIDEND_ADJUSTED.value
    else:
        df["adjustment_factor"] = 1.0
        df["adjusted_close"] = df["unadjusted_close"]
        df["adjustment_method"] = AdjustmentMethod.UNADJUSTED.value

    df = df.drop(columns=["date_dt"])
    return df


class CorporateActionProcessor:
    """Fetches, stores, and applies NSE corporate action adjustments."""

    def __init__(self, config: AppConfig, client: NSEClient | None = None) -> None:
        self.config = config
        self.client = client or NSEClient(config.ingestion)

    def fetch_for_symbol(self, symbol: str, start_date: date, end_date: date) -> pd.DataFrame:
        """Fetch corporate actions for a symbol; returns empty normalized frame on failure."""
        retrieval_ts = datetime.now(timezone.utc).isoformat()
        try:
            raw = self.client.fetch_corporate_actions(symbol=symbol, start_date=start_date, end_date=end_date)
            df = normalize_nse_corporate_actions(raw, symbol=symbol, retrieval_timestamp=retrieval_ts)
            if not df.empty:
                ca_dir = self.config.resolve_path(self.config.paths.data_raw) / "corporate_actions"
                ca_dir.mkdir(parents=True, exist_ok=True)
                df.to_parquet(ca_dir / f"{symbol.upper()}.parquet", index=False)
            return df
        except NSEClientError as exc:
            logger.warning("Skipping live corporate actions for %s: %s", symbol, exc)
            return normalize_nse_corporate_actions([], symbol=symbol, retrieval_timestamp=retrieval_ts)
