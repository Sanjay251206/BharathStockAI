"""Data governance and schema contracts for BharatStock AI Phase 1.

Every ingested dataset enforces explicit provenance fields:
- source
- retrieval_timestamp
- effective_date
- publication_timestamp
- data_frequency
- units
- missing_data_status
- adjustment_method
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DataSource(str, Enum):
    """Explicitly labeled data provenance identifiers."""

    NSE_OFFICIAL_EQUITY_L = "nse_official_equity_l"
    NSE_OFFICIAL_HISTORICAL = "nse_official_historical"
    NSE_OFFICIAL_CORP_ACTIONS = "nse_official_corp_actions"
    NSE_LOCAL_REFERENCE_CSV = "nse_local_reference_csv"
    YFINANCE_SECONDARY = "yfinance_secondary"
    TEST_FIXTURE = "test_fixture"


class AdjustmentMethod(str, Enum):
    """Explicit price adjustment status to prevent silent mixing."""

    UNADJUSTED = "unadjusted"
    SPLIT_AND_DIVIDEND_ADJUSTED = "split_and_dividend_adjusted"
    CORPORATE_ACTION_ADJUSTED = "corporate_action_adjusted"
    RAW_EXCHANGE = "raw_exchange"
    NOT_APPLICABLE = "not_applicable"


class MissingDataStatus(str, Enum):
    """Record-level completeness flag."""

    COMPLETE = "complete"
    PARTIAL_VOLUME_MISSING = "partial_volume_missing"
    PARTIAL_DELIVERY_MISSING = "partial_delivery_missing"
    PARTIAL_METADATA_MISSING = "partial_metadata_missing"
    MISSING = "missing"


class ProvenanceMetadata(BaseModel):
    """Standard governance metadata attached to every data record."""

    source: str
    retrieval_timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    effective_date: str
    publication_timestamp: Optional[str] = None
    data_frequency: str
    units: str
    missing_data_status: str = MissingDataStatus.COMPLETE.value
    adjustment_method: str = AdjustmentMethod.UNADJUSTED.value


class SecurityMasterRecord(BaseModel):
    """Canonical NSE equity master record."""

    symbol: str
    exchange: str = "NSE"
    company_name: str
    series: str
    isin: str
    date_of_listing: Optional[date] = None
    paid_up_value: Optional[float] = None
    market_lot: Optional[int] = None
    face_value: Optional[float] = None
    is_eligible: bool = True
    eligibility_reason: str = "eligible_eq_series"
    source: str
    retrieval_timestamp: str
    effective_date: str
    publication_timestamp: Optional[str] = None
    data_frequency: str = "reference"
    units: str = "INR"
    missing_data_status: str = MissingDataStatus.COMPLETE.value
    adjustment_method: str = AdjustmentMethod.NOT_APPLICABLE.value


OHLCV_REQUIRED_COLUMNS: tuple[str, ...] = (
    "symbol",
    "exchange",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "source",
    "retrieval_timestamp",
    "effective_date",
    "publication_timestamp",
    "data_frequency",
    "units",
    "missing_data_status",
    "adjustment_method",
)

PROCESSED_OHLCV_COLUMNS: tuple[str, ...] = (
    "symbol",
    "exchange",
    "date",
    "open",
    "high",
    "low",
    "unadjusted_close",
    "adjusted_close",
    "adjustment_factor",
    "volume",
    "turnover",
    "trades",
    "delivery_qty",
    "delivery_pct",
    "source",
    "is_official_source",
    "retrieval_timestamp",
    "effective_date",
    "publication_timestamp",
    "data_frequency",
    "units",
    "missing_data_status",
    "adjustment_method",
)
