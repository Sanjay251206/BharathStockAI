"""Unit tests for the DataValidator quality and governance checks."""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.data_ingestion.schemas import AdjustmentMethod, DataSource, MissingDataStatus
from src.data_validation.validator import DataValidator
from src.utils.config import ValidationSettings


def _make_valid_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": ["TCS", "TCS", "TCS"],
            "exchange": ["NSE", "NSE", "NSE"],
            "date": ["2026-11-27", "2026-11-30", "2026-12-01"],
            "open": [4000.0, 4020.0, 4050.0],
            "high": [4040.0, 4060.0, 4090.0],
            "low": [3980.0, 4010.0, 4040.0],
            "unadjusted_close": [4025.0, 4050.0, 4080.0],
            "adjusted_close": [4025.0, 4050.0, 4080.0],
            "adjustment_factor": [1.0, 1.0, 1.0],
            "volume": [1500000.0, 1600000.0, 1400000.0],
            "source": [DataSource.TEST_FIXTURE.value] * 3,
            "is_official_source": [True] * 3,
            "retrieval_timestamp": ["2026-12-01T12:00:00+00:00"] * 3,
            "effective_date": ["2026-11-27", "2026-11-30", "2026-12-01"],
            "publication_timestamp": ["2026-11-27", "2026-11-30", "2026-12-01"],
            "data_frequency": ["1d"] * 3,
            "units": ["INR"] * 3,
            "missing_data_status": [MissingDataStatus.COMPLETE.value] * 3,
            "adjustment_method": [AdjustmentMethod.UNADJUSTED.value] * 3,
        }
    )


def test_validator_passes_clean_data() -> None:
    validator = DataValidator(ValidationSettings())
    summary = validator.validate_symbol(_make_valid_df(), symbol="TCS", reference_date=date(2026, 12, 2))
    assert summary.passed is True
    assert summary.is_stale is False
    assert summary.duplicate_dates == 0
    assert summary.ohlc_inconsistent_rows == 0


def test_validator_catches_ohlc_dupes_future_and_mixed_adjustment() -> None:
    df = _make_valid_df()
    # Inject duplicate date, inconsistent high < close, future date, and mixed adjustment
    df.loc[1, "date"] = "2026-11-27"
    df.loc[0, "high"] = 3900.0
    df.loc[2, "date"] = "2026-12-15"
    df.loc[2, "adjustment_method"] = AdjustmentMethod.SPLIT_AND_DIVIDEND_ADJUSTED.value

    validator = DataValidator(ValidationSettings())
    summary = validator.validate_symbol(df, symbol="TCS", reference_date=date(2026, 12, 2))

    assert summary.passed is False
    assert summary.duplicate_dates == 2
    assert summary.ohlc_inconsistent_rows >= 1
    assert summary.future_date_rows == 1
    assert summary.mixed_adjustment_detected is True


def test_validator_flags_extreme_jump_unless_explained_by_ca() -> None:
    df = _make_valid_df()
    # 50% split-like step down on 2026-11-30 and remain post-split on 2026-12-01
    df.loc[1, "adjusted_close"] = 2000.0
    df.loc[2, "adjusted_close"] = 2015.0
    validator = DataValidator(ValidationSettings())

    unexplained = validator.validate_symbol(df, symbol="TCS", reference_date=date(2026, 12, 2))
    assert unexplained.unexplained_jump_rows == 1

    actions = pd.DataFrame({"ex_date": ["2026-11-30"]})
    explained = validator.validate_symbol(df, symbol="TCS", actions_df=actions, reference_date=date(2026, 12, 2))
    assert explained.unexplained_jump_rows == 0
