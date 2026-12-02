"""Integration tests for Parquet/DuckDB/SQLite storage and Phase 1 pipeline."""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd

from src.data_ingestion.market_data_loader import HistoricalMarketDataLoader
from src.data_ingestion.schemas import AdjustmentMethod, DataSource, MissingDataStatus
from src.pipelines.phase1_pipeline import run_phase1_pipeline
from src.utils.config import load_config


SAMPLE_EQUITY_CSV = """SYMBOL,NAME OF COMPANY, SERIES, DATE OF LISTING, PAID UP VALUE, MARKET LOT, ISIN NUMBER, FACE VALUE
RELIANCE,Reliance Industries Limited, EQ, 29-NOV-1977, 10, 1, INE002A01018, 10
INFY,Infosys Limited, EQ, 08-FEB-1995, 5, 1, INE009A01021, 5
"""


def test_phase1_pipeline_end_to_end_with_stubbed_network(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "configs").mkdir(parents=True)
    (tmp_path / "data" / "reference").mkdir(parents=True)
    (tmp_path / "data" / "reference" / "nse_equity_l.csv").write_text(SAMPLE_EQUITY_CSV, encoding="utf-8")
    (tmp_path / "configs" / "settings.yaml").write_text(
        """
universe:
  pilot_symbols: ["RELIANCE", "INFY"]
  benchmark_indices: []
""",
        encoding="utf-8",
    )

    def fake_fetch_yfinance(self, yf_ticker: str, canonical_symbol: str, start_date: date, end_date: date) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "symbol": [canonical_symbol, canonical_symbol],
                "exchange": ["NSE", "NSE"],
                "date": ["2026-11-30", "2026-12-01"],
                "open": [100.0, 102.0],
                "high": [103.0, 105.0],
                "low": [99.0, 101.0],
                "close": [102.0, 104.0],
                "source_adjusted_close": [102.0, 104.0],
                "volume": [10000.0, 12000.0],
                "turnover": [pd.NA, pd.NA],
                "trades": [pd.NA, pd.NA],
                "delivery_qty": [pd.NA, pd.NA],
                "delivery_pct": [pd.NA, pd.NA],
                "source": [DataSource.YFINANCE_SECONDARY.value] * 2,
                "is_official_source": [False, False],
                "retrieval_timestamp": ["2026-12-02T00:00:00+00:00"] * 2,
                "effective_date": ["2026-11-30", "2026-12-01"],
                "publication_timestamp": ["2026-11-30", "2026-12-01"],
                "data_frequency": ["1d", "1d"],
                "units": ["INR", "INR"],
                "missing_data_status": [MissingDataStatus.PARTIAL_DELIVERY_MISSING.value] * 2,
                "adjustment_method": [AdjustmentMethod.UNADJUSTED.value] * 2,
            }
        )

    monkeypatch.setattr(HistoricalMarketDataLoader, "_fetch_yfinance", fake_fetch_yfinance)

    cfg = load_config(project_root=tmp_path)
    result = run_phase1_pipeline(
        config=cfg,
        pilot_mode=True,
        prefer_nse_official=False,
        include_benchmarks=False,
        end_date_override=date(2026, 12, 2),
    )

    assert result["status"] == "completed"
    assert result["duckdb_counts"]["market_rows"] == 4
    assert result["duckdb_counts"]["distinct_symbols"] == 2
    assert (tmp_path / "data" / "processed" / "market_data" / "RELIANCE.parquet").exists()
    assert (tmp_path / "data" / "processed" / "market_data" / "INFY.parquet").exists()

    # Check all 4 governance report pairs were generated
    assert len(result["report_paths"]) == 8
    for p in result["report_paths"].values():
        assert Path(p).exists()

    # Check SQLite metadata tables populated
    with sqlite3.connect(cfg.resolve_path(cfg.paths.sqlite_metadata_path)) as conn:
        runs = conn.execute("SELECT COUNT(*) FROM ingestion_runs").fetchone()[0]
        fresh = conn.execute("SELECT COUNT(*) FROM data_freshness").fetchone()[0]
        assert runs == 1
        assert fresh == 2
