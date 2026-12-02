"""Historical market data ingestion with explicit source provenance.

Primary source: NSE Official Historical API (is_official_source=True).
Secondary source: yfinance prototyping adapter (is_official_source=False), used
only when enabled in config and primary NSE fetch fails or is unavailable.
Every failure is logged explicitly; missing data is never fabricated.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd
import yfinance as yf

from src.data_ingestion.nse_client import NSEClient, NSEClientError
from src.data_ingestion.schemas import (
    AdjustmentMethod,
    DataSource,
    MissingDataStatus,
)
from src.utils.config import AppConfig

logger = logging.getLogger("bharatstock.data_ingestion.market_data_loader")


@dataclass
class IngestionAttempt:
    """Audit record of a single symbol ingestion attempt."""

    symbol: str
    provider: str
    is_official_source: bool
    status: str  # "success" | "empty" | "failed"
    rows_fetched: int
    error_message: str
    retrieval_timestamp: str
    duration_ms: float


def normalize_nse_historical_rows(
    rows: list[dict[str, Any]],
    symbol: str,
    retrieval_timestamp: str,
) -> pd.DataFrame:
    """Normalize NSE historical equity JSON payload into canonical raw OHLCV schema."""
    records: list[dict[str, Any]] = []
    for row in rows:
        dt = pd.to_datetime(row.get("CH_TIMESTAMP") or row.get("mTIMESTAMP"), errors="coerce")
        if pd.isna(dt):
            continue
        date_str = dt.strftime("%Y-%m-%d")
        volume = pd.to_numeric(row.get("CH_TOT_TRADED_QTY"), errors="coerce")
        delivery_qty = pd.to_numeric(row.get("COP_DELIV_QTY"), errors="coerce")

        missing_status = MissingDataStatus.COMPLETE.value
        if pd.isna(volume):
            missing_status = MissingDataStatus.PARTIAL_VOLUME_MISSING.value
        elif pd.isna(delivery_qty):
            missing_status = MissingDataStatus.PARTIAL_DELIVERY_MISSING.value

        records.append(
            {
                "symbol": symbol.upper(),
                "exchange": "NSE",
                "date": date_str,
                "open": pd.to_numeric(row.get("CH_OPENING_PRICE"), errors="coerce"),
                "high": pd.to_numeric(row.get("CH_TRADE_HIGH_PRICE"), errors="coerce"),
                "low": pd.to_numeric(row.get("CH_TRADE_LOW_PRICE"), errors="coerce"),
                "close": pd.to_numeric(row.get("CH_CLOSING_PRICE"), errors="coerce"),
                "source_adjusted_close": pd.NA,
                "volume": volume,
                "turnover": pd.to_numeric(row.get("CH_TOT_TRADED_VAL"), errors="coerce"),
                "trades": pd.to_numeric(row.get("CH_TOTAL_TRADES"), errors="coerce"),
                "delivery_qty": delivery_qty,
                "delivery_pct": pd.to_numeric(row.get("COP_DELIV_PERC"), errors="coerce"),
                "source": DataSource.NSE_OFFICIAL_HISTORICAL.value,
                "is_official_source": True,
                "retrieval_timestamp": retrieval_timestamp,
                "effective_date": date_str,
                "publication_timestamp": date_str,
                "data_frequency": "1d",
                "units": "INR",
                "missing_data_status": missing_status,
                "adjustment_method": AdjustmentMethod.RAW_EXCHANGE.value,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        return df
    return df.drop_duplicates(subset=["symbol", "date"]).sort_values("date").reset_index(drop=True)


def normalize_yfinance_frame(
    yf_df: pd.DataFrame,
    symbol: str,
    retrieval_timestamp: str,
    exchange: str = "NSE",
) -> pd.DataFrame:
    """Normalize a yfinance DataFrame (auto_adjust=False) into canonical raw OHLCV schema."""
    if yf_df is None or yf_df.empty:
        return pd.DataFrame()

    df = yf_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]
    df = df.reset_index()

    date_col = "Date" if "Date" in df.columns else df.columns[0]
    dt_series = pd.to_datetime(df[date_col], errors="coerce")
    valid_mask = dt_series.notna()
    df = df.loc[valid_mask].copy()
    date_strs = dt_series.loc[valid_mask].dt.strftime("%Y-%m-%d")

    vol_series = pd.to_numeric(df.get("Volume"), errors="coerce")
    missing_flags = vol_series.isna().map(
        lambda is_na: (
            MissingDataStatus.PARTIAL_VOLUME_MISSING.value
            if is_na
            else MissingDataStatus.PARTIAL_DELIVERY_MISSING.value
        )
    )

    adj_close = (
        pd.to_numeric(df["Adj Close"], errors="coerce")
        if "Adj Close" in df.columns
        else pd.Series(pd.NA, index=df.index)
    )

    out = pd.DataFrame(
        {
            "symbol": symbol.upper(),
            "exchange": exchange,
            "date": date_strs.values,
            "open": pd.to_numeric(df["Open"], errors="coerce").values,
            "high": pd.to_numeric(df["High"], errors="coerce").values,
            "low": pd.to_numeric(df["Low"], errors="coerce").values,
            "close": pd.to_numeric(df["Close"], errors="coerce").values,
            "source_adjusted_close": adj_close.values,
            "volume": vol_series.values,
            "turnover": pd.NA,
            "trades": pd.NA,
            "delivery_qty": pd.NA,
            "delivery_pct": pd.NA,
            "source": DataSource.YFINANCE_SECONDARY.value,
            "is_official_source": False,
            "retrieval_timestamp": retrieval_timestamp,
            "effective_date": date_strs.values,
            "publication_timestamp": date_strs.values,
            "data_frequency": "1d",
            "units": "INR",
            "missing_data_status": missing_flags.values,
            "adjustment_method": AdjustmentMethod.UNADJUSTED.value,
        }
    )
    return out.drop_duplicates(subset=["symbol", "date"]).sort_values("date").reset_index(drop=True)


class HistoricalMarketDataLoader:
    """Downloads raw historical market data with source attribution and audit logging."""

    def __init__(self, config: AppConfig, nse_client: NSEClient | None = None) -> None:
        self.config = config
        self.nse_client = nse_client or NSEClient(config.ingestion)

    def _fetch_yfinance(self, yf_ticker: str, canonical_symbol: str, start_date: date, end_date: date) -> pd.DataFrame:
        retrieval_ts = datetime.now(timezone.utc).isoformat()
        # yfinance end date is exclusive, add 1 day via inclusive timestamp
        end_exclusive = pd.Timestamp(end_date) + pd.Timedelta(days=1)
        raw = yf.download(
            tickers=yf_ticker,
            start=start_date.strftime("%Y-%m-%d"),
            end=end_exclusive.strftime("%Y-%m-%d"),
            interval="1d",
            auto_adjust=False,
            actions=False,
            progress=False,
            threads=False,
        )
        return normalize_yfinance_frame(raw, symbol=canonical_symbol, retrieval_timestamp=retrieval_ts)

    def ingest_symbol(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        is_index: bool = False,
        prefer_nse_official: bool = True,
        existing_processed_path: Any = None,
        incremental: bool = True,
    ) -> tuple[pd.DataFrame, list[IngestionAttempt]]:
        """Ingest daily OHLCV for a symbol, supporting incremental updates and audit logging."""
        from datetime import timedelta
        from pathlib import Path

        attempts: list[IngestionAttempt] = []
        canonical = symbol.upper()
        fetch_start = start_date
        existing_raw_df = pd.DataFrame()

        if incremental and existing_processed_path is not None:
            p = Path(existing_processed_path)
            if p.exists():
                try:
                    prev = pd.read_parquet(p)
                    if not prev.empty and "date" in prev.columns:
                        max_prev = pd.to_datetime(prev["date"]).max().date()
                        min_prev = pd.to_datetime(prev["date"]).min().date()
                        if min_prev <= start_date + timedelta(days=7) and max_prev >= end_date:
                            return pd.DataFrame(), attempts
                        if min_prev <= start_date + timedelta(days=7) and max_prev < end_date:
                            fetch_start = max(start_date, max_prev - timedelta(days=3))
                            existing_raw_df = prev
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Incremental cache read skipped for %s: %s", canonical, exc)

        df = pd.DataFrame()

        if prefer_nse_official and not is_index:
            t0 = datetime.now(timezone.utc)
            try:
                rows = self.nse_client.fetch_historical_equity(
                    symbol=canonical,
                    start_date=fetch_start,
                    end_date=end_date,
                )
                df = normalize_nse_historical_rows(rows, symbol=canonical, retrieval_timestamp=t0.isoformat())
                dt_ms = (datetime.now(timezone.utc) - t0).total_seconds() * 1000.0
                attempts.append(
                    IngestionAttempt(
                        symbol=canonical,
                        provider=DataSource.NSE_OFFICIAL_HISTORICAL.value,
                        is_official_source=True,
                        status="success" if not df.empty else "empty",
                        rows_fetched=len(df),
                        error_message="" if not df.empty else "NSE returned 0 rows",
                        retrieval_timestamp=t0.isoformat(),
                        duration_ms=round(dt_ms, 2),
                    )
                )
            except NSEClientError as exc:
                dt_ms = (datetime.now(timezone.utc) - t0).total_seconds() * 1000.0
                logger.warning("Primary NSE fetch failed for %s: %s", canonical, exc)
                attempts.append(
                    IngestionAttempt(
                        symbol=canonical,
                        provider=DataSource.NSE_OFFICIAL_HISTORICAL.value,
                        is_official_source=True,
                        status="failed",
                        rows_fetched=0,
                        error_message=str(exc),
                        retrieval_timestamp=t0.isoformat(),
                        duration_ms=round(dt_ms, 2),
                    )
                )

        if df.empty and self.config.ingestion.allow_yfinance_secondary_fallback:
            yf_ticker = canonical if is_index or canonical.startswith("^") else f"{canonical}.NS"
            t1 = datetime.now(timezone.utc)
            try:
                df = self._fetch_yfinance(
                    yf_ticker=yf_ticker,
                    canonical_symbol=canonical,
                    start_date=fetch_start,
                    end_date=end_date,
                )
                dt_ms = (datetime.now(timezone.utc) - t1).total_seconds() * 1000.0
                attempts.append(
                    IngestionAttempt(
                        symbol=canonical,
                        provider=DataSource.YFINANCE_SECONDARY.value,
                        is_official_source=False,
                        status="success" if not df.empty else "empty",
                        rows_fetched=len(df),
                        error_message="" if not df.empty else f"yfinance returned 0 rows for {yf_ticker}",
                        retrieval_timestamp=t1.isoformat(),
                        duration_ms=round(dt_ms, 2),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                dt_ms = (datetime.now(timezone.utc) - t1).total_seconds() * 1000.0
                logger.error("Secondary yfinance fetch failed for %s (%s): %s", canonical, yf_ticker, exc)
                attempts.append(
                    IngestionAttempt(
                        symbol=canonical,
                        provider=DataSource.YFINANCE_SECONDARY.value,
                        is_official_source=False,
                        status="failed",
                        rows_fetched=0,
                        error_message=str(exc),
                        retrieval_timestamp=t1.isoformat(),
                        duration_ms=round(dt_ms, 2),
                    )
                )

        if not df.empty and not existing_raw_df.empty:
            # Only merge incrementally when source matches so we never silently mix adjustment regimes
            prev_source = str(existing_raw_df["source"].iloc[0]) if "source" in existing_raw_df.columns else ""
            new_source = str(df["source"].iloc[0])
            if prev_source == new_source:
                if "unadjusted_close" in existing_raw_df.columns and "close" not in existing_raw_df.columns:
                    existing_raw_df = existing_raw_df.rename(columns={"unadjusted_close": "close"})
                combined = pd.concat([existing_raw_df, df], ignore_index=True)
                df = combined.drop_duplicates(subset=["symbol", "date"], keep="last").sort_values("date").reset_index(drop=True)

        if not df.empty:
            source_name = str(df["source"].iloc[0])
            raw_dir = (
                self.config.resolve_path(self.config.paths.data_raw)
                / "market_data"
                / f"source={source_name}"
            )
            raw_dir.mkdir(parents=True, exist_ok=True)
            safe_sym = canonical.replace("^", "IDX_")
            df.to_parquet(raw_dir / f"{safe_sym}.parquet", index=False)

        return df, attempts
