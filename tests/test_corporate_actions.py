"""Unit tests for corporate action parsing and price adjustment separation."""

from __future__ import annotations

import pandas as pd

from src.data_ingestion.corporate_actions import (
    apply_corporate_action_adjustments,
    normalize_nse_corporate_actions,
    parse_bonus_ratio,
    parse_split_ratio,
)
from src.data_ingestion.schemas import AdjustmentMethod


def test_parse_split_and_bonus_ratios() -> None:
    split_subj = "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share"
    assert parse_split_ratio(split_subj) == 5.0
    assert parse_bonus_ratio("Bonus 1:1") == 2.0
    assert parse_bonus_ratio("Bonus 1:2") == 1.5


def test_apply_corporate_action_adjustments_preserves_unadjusted_close() -> None:
    ohlcv = pd.DataFrame(
        {
            "symbol": ["TEST", "TEST", "TEST"],
            "date": ["2024-05-01", "2024-05-02", "2024-05-03"],
            "open": [1000.0, 200.0, 205.0],
            "high": [1010.0, 206.0, 210.0],
            "low": [990.0, 198.0, 202.0],
            "close": [1000.0, 204.0, 208.0],
            "volume": [10000, 50000, 45000],
        }
    )
    actions = normalize_nse_corporate_actions(
        raw_records=[
            {
                "exDate": "02-May-2024",
                "subject": "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share",
            }
        ],
        symbol="TEST",
        retrieval_timestamp="2024-05-05T00:00:00+00:00",
    )

    adjusted = apply_corporate_action_adjustments(ohlcv, actions_df=actions)
    assert adjusted["unadjusted_close"].tolist() == [1000.0, 204.0, 208.0]
    assert adjusted["adjusted_close"].tolist() == [200.0, 204.0, 208.0]
    assert adjusted["adjustment_factor"].tolist() == [0.2, 1.0, 1.0]
    assert (adjusted["adjustment_method"] == AdjustmentMethod.CORPORATE_ACTION_ADJUSTED.value).all()


def test_apply_source_adjusted_close_without_overwriting_raw_close() -> None:
    ohlcv = pd.DataFrame(
        {
            "symbol": ["RELIANCE", "RELIANCE"],
            "date": ["2024-01-01", "2024-01-02"],
            "open": [2500.0, 2510.0],
            "high": [2520.0, 2530.0],
            "low": [2490.0, 2505.0],
            "close": [2510.0, 2525.0],
            "source_adjusted_close": [2485.0, 2525.0],
            "volume": [100000, 120000],
        }
    )
    out = apply_corporate_action_adjustments(ohlcv)
    assert out["unadjusted_close"].tolist() == [2510.0, 2525.0]
    assert out["adjusted_close"].tolist() == [2485.0, 2525.0]
    assert (out["adjustment_method"] == AdjustmentMethod.SPLIT_AND_DIVIDEND_ADJUSTED.value).all()
