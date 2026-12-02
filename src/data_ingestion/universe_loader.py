"""NSE security-universe discovery and eligibility manager.

Loads the official NSE EQUITY_L.csv master list (or a previously downloaded
local snapshot in data/reference/), filters eligible EQ-series securities,
attaches full data governance metadata, and stores raw + processed Parquet.
"""

from __future__ import annotations

import io
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data_ingestion.nse_client import NSEClient, NSEClientError
from src.data_ingestion.schemas import (
    AdjustmentMethod,
    DataSource,
    MissingDataStatus,
)
from src.utils.config import AppConfig

logger = logging.getLogger("bharatstock.data_ingestion.universe_loader")


def parse_nse_equity_csv(
    csv_text: str,
    source: str,
    retrieval_timestamp: str,
    eligible_series: tuple[str, ...] | list[str] = ("EQ",),
) -> pd.DataFrame:
    """Parse NSE EQUITY_L.csv into a standardized universe DataFrame."""
    df = pd.read_csv(io.StringIO(csv_text), dtype=str)
    df.columns = [str(col).strip().upper() for col in df.columns]

    rename_map = {
        "SYMBOL": "symbol",
        "NAME OF COMPANY": "company_name",
        "SERIES": "series",
        "DATE OF LISTING": "date_of_listing",
        "PAID UP VALUE": "paid_up_value",
        "MARKET LOT": "market_lot",
        "ISIN NUMBER": "isin",
        "FACE VALUE": "face_value",
    }
    missing_cols = [col for col in ("SYMBOL", "NAME OF COMPANY", "SERIES", "ISIN NUMBER") if col not in df.columns]
    if missing_cols:
        raise ValueError(f"NSE equity CSV missing required columns: {missing_cols}")

    df = df.rename(columns=rename_map)
    for text_col in ("symbol", "company_name", "series", "isin"):
        if text_col in df.columns:
            df[text_col] = df[text_col].astype(str).str.strip()

    df["symbol"] = df["symbol"].str.upper()
    df["series"] = df["series"].str.upper()
    df["exchange"] = "NSE"

    if "date_of_listing" in df.columns:
        df["date_of_listing"] = pd.to_datetime(
            df["date_of_listing"].str.strip(), format="%d-%b-%Y", errors="coerce"
        ).dt.strftime("%Y-%m-%d")
    else:
        df["date_of_listing"] = None

    for num_col in ("paid_up_value", "face_value"):
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
        else:
            df[num_col] = pd.NA

    if "market_lot" in df.columns:
        df["market_lot"] = pd.to_numeric(df["market_lot"], errors="coerce").astype("Int64")
    else:
        df["market_lot"] = pd.Series(pd.NA, index=df.index, dtype="Int64")

    allowed = {s.upper() for s in eligible_series}
    valid_isin = df["isin"].str.match(r"^IN[A-Z0-9]{10}$", na=False)
    in_series = df["series"].isin(allowed)

    df["is_eligible"] = in_series & valid_isin
    df["eligibility_reason"] = "eligible_eq_series"
    df.loc[~in_series, "eligibility_reason"] = "excluded_series"
    df.loc[in_series & ~valid_isin, "eligibility_reason"] = "invalid_isin"

    effective_day = retrieval_timestamp[:10]
    df["source"] = source
    df["retrieval_timestamp"] = retrieval_timestamp
    df["effective_date"] = effective_day
    df["publication_timestamp"] = effective_day
    df["data_frequency"] = "reference"
    df["units"] = "INR"
    df["missing_data_status"] = MissingDataStatus.COMPLETE.value
    df.loc[df["date_of_listing"].isna() | df["face_value"].isna(), "missing_data_status"] = (
        MissingDataStatus.PARTIAL_METADATA_MISSING.value
    )
    df["adjustment_method"] = AdjustmentMethod.NOT_APPLICABLE.value

    ordered_cols = [
        "symbol",
        "exchange",
        "company_name",
        "series",
        "isin",
        "date_of_listing",
        "paid_up_value",
        "market_lot",
        "face_value",
        "is_eligible",
        "eligibility_reason",
        "source",
        "retrieval_timestamp",
        "effective_date",
        "publication_timestamp",
        "data_frequency",
        "units",
        "missing_data_status",
        "adjustment_method",
    ]
    return df[ordered_cols].drop_duplicates(subset=["symbol", "series"]).reset_index(drop=True)


class SecurityUniverseManager:
    """Discovers, validates, and persists the eligible NSE equity universe."""

    def __init__(self, config: AppConfig, client: NSEClient | None = None) -> None:
        self.config = config
        self.client = client or NSEClient(config.ingestion)

    def load_universe(self, prefer_live: bool = True, pilot_only: bool = False) -> tuple[pd.DataFrame, dict[str, str]]:
        """Load the NSE security universe from live NSE CSV or cached local reference CSV.

        Returns the processed DataFrame and a metadata dict describing source status.
        """
        retrieval_ts = datetime.now(timezone.utc).isoformat()
        raw_dir = self.config.resolve_path(self.config.paths.data_raw) / "universe"
        processed_dir = self.config.resolve_path(self.config.paths.data_processed) / "universe"
        local_ref = self.config.resolve_path(self.config.universe.local_reference_csv)
        raw_dir.mkdir(parents=True, exist_ok=True)
        processed_dir.mkdir(parents=True, exist_ok=True)

        csv_text: str | None = None
        source = DataSource.NSE_OFFICIAL_EQUITY_L.value
        fallback_reason = ""

        if prefer_live:
            try:
                csv_text = self.client.download_text(self.config.universe.nse_equity_list_url)
                local_ref.parent.mkdir(parents=True, exist_ok=True)
                local_ref.write_text(csv_text, encoding="utf-8")
                logger.info("Downloaded official NSE EQUITY_L.csv (%d bytes)", len(csv_text))
            except NSEClientError as exc:
                fallback_reason = str(exc)
                logger.warning("Live NSE EQUITY_L.csv download failed (%s); checking local cache", exc)

        if csv_text is None:
            if local_ref.exists():
                csv_text = local_ref.read_text(encoding="utf-8")
                source = DataSource.NSE_LOCAL_REFERENCE_CSV.value
                logger.info("Loaded NSE security universe from local reference CSV: %s", local_ref)
            else:
                raise RuntimeError(
                    "Unable to load NSE security universe: live download failed and no local "
                    f"reference CSV found at {local_ref}. Last error: {fallback_reason}"
                )

        # Save raw immutable snapshot with timestamp
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        raw_csv_path = raw_dir / f"nse_equity_l_{stamp}.csv"
        raw_csv_path.write_text(csv_text, encoding="utf-8")

        universe_df = parse_nse_equity_csv(
            csv_text=csv_text,
            source=source,
            retrieval_timestamp=retrieval_ts,
            eligible_series=self.config.universe.eligible_series,
        )

        # Persist full processed master Parquet
        full_parquet_path = processed_dir / "nse_eq_universe.parquet"
        universe_df.to_parquet(full_parquet_path, index=False)

        if pilot_only and self.config.universe.pilot_symbols:
            pilot_set = {s.upper() for s in self.config.universe.pilot_symbols}
            filtered = universe_df[universe_df["symbol"].isin(pilot_set) & universe_df["is_eligible"]].copy()
            filtered.to_parquet(processed_dir / "nse_pilot_universe.parquet", index=False)
            result_df = filtered.reset_index(drop=True)
        else:
            result_df = universe_df[universe_df["is_eligible"]].reset_index(drop=True)

        meta = {
            "source": source,
            "retrieval_timestamp": retrieval_ts,
            "raw_snapshot_path": str(raw_csv_path),
            "processed_parquet_path": str(full_parquet_path),
            "total_records": str(len(universe_df)),
            "eligible_records": str(int(universe_df["is_eligible"].sum())),
            "returned_records": str(len(result_df)),
            "fallback_reason": fallback_reason,
        }
        return result_df, meta
