"""Unit tests for NSE security-universe discovery and eligibility filtering."""

from __future__ import annotations

from pathlib import Path

from src.data_ingestion.schemas import DataSource
from src.data_ingestion.universe_loader import SecurityUniverseManager, parse_nse_equity_csv
from src.utils.config import load_config


SAMPLE_EQUITY_CSV = """SYMBOL,NAME OF COMPANY, SERIES, DATE OF LISTING, PAID UP VALUE, MARKET LOT, ISIN NUMBER, FACE VALUE
RELIANCE,Reliance Industries Limited, EQ, 29-NOV-1977, 10, 1, INE002A01018, 10
TCS,Tata Consultancy Services Limited, EQ, 25-AUG-2004, 1, 1, INE467B01029, 1
SMECO,Sample SME Security, SM, 01-JAN-2022, 10, 1000, INE999Z01011, 10
BADISIN,Invalid ISIN Corp, EQ, 10-MAY-2015, 10, 1, INVALID123, 10
"""


def test_parse_nse_equity_csv_filters_eq_and_valid_isin() -> None:
    df = parse_nse_equity_csv(
        csv_text=SAMPLE_EQUITY_CSV,
        source=DataSource.NSE_OFFICIAL_EQUITY_L.value,
        retrieval_timestamp="2026-12-01T10:00:00+00:00",
        eligible_series=("EQ",),
    )
    assert len(df) == 4
    eligible = df[df["is_eligible"]]["symbol"].tolist()
    assert eligible == ["RELIANCE", "TCS"]

    reasons = dict(zip(df["symbol"], df["eligibility_reason"]))
    assert reasons["SMECO"] == "excluded_series"
    assert reasons["BADISIN"] == "invalid_isin"
    assert (df["source"] == DataSource.NSE_OFFICIAL_EQUITY_L.value).all()
    assert (df["date_of_listing"].iloc[0]) == "1977-11-29"


def test_universe_manager_uses_local_reference_and_writes_parquet(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir(parents=True)
    (tmp_path / "data" / "reference").mkdir(parents=True)
    (tmp_path / "data" / "reference" / "nse_equity_l.csv").write_text(SAMPLE_EQUITY_CSV, encoding="utf-8")
    (tmp_path / "configs" / "settings.yaml").write_text(
        """
universe:
  pilot_symbols: ["RELIANCE"]
""",
        encoding="utf-8",
    )

    cfg = load_config(project_root=tmp_path)
    mgr = SecurityUniverseManager(cfg)
    df, meta = mgr.load_universe(prefer_live=False, pilot_only=True)

    assert len(df) == 1
    assert df.iloc[0]["symbol"] == "RELIANCE"
    assert meta["source"] == DataSource.NSE_LOCAL_REFERENCE_CSV.value
    assert Path(meta["processed_parquet_path"]).exists()
    assert (tmp_path / "data" / "processed" / "universe" / "nse_pilot_universe.parquet").exists()
