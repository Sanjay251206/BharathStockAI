"""Parquet, DuckDB, and SQLite metadata/application storage manager for BharatStock AI.

- Parquet: stores processed market time-series, universe master, and feature tables.
- DuckDB: analytical SQL engine querying Parquet files directly via views
  (v_nse_universe, v_daily_ohlcv, v_features).
- SQLite: local application database for ingestion audits, portfolio holdings,
  transactions, fundamentals snapshots, news articles, model registry, and backtests.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.data_ingestion.market_data_loader import IngestionAttempt
from src.data_ingestion.schemas import PROCESSED_OHLCV_COLUMNS
from src.data_validation.validator import SymbolValidationSummary
from src.utils.config import AppConfig

logger = logging.getLogger("bharatstock.preprocessing.storage")


class StorageManager:
    """Manages Parquet files, DuckDB analytical views, and SQLite metadata/application tables."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.processed_dir = config.resolve_path(config.paths.data_processed)
        self.market_processed_dir = self.processed_dir / "market_data"
        self.market_processed_dir.mkdir(parents=True, exist_ok=True)
        self.features_dir = config.resolve_path(config.paths.data_features)
        self.features_dir.mkdir(parents=True, exist_ok=True)
        self.duckdb_path = config.resolve_path(config.paths.duckdb_path)
        self.sqlite_path = config.resolve_path(config.paths.sqlite_metadata_path)
        self._init_sqlite_schema()

    def _init_sqlite_schema(self) -> None:
        """Create local SQLite metadata and application tables if they do not exist."""
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ingestion_runs (
                    run_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    mode TEXT NOT NULL,
                    symbols_requested INTEGER NOT NULL,
                    symbols_succeeded INTEGER NOT NULL,
                    status TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ingestion_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    is_official_source INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    rows_fetched INTEGER NOT NULL,
                    error_message TEXT,
                    retrieval_timestamp TEXT NOT NULL,
                    duration_ms REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS data_freshness (
                    symbol TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    is_official_source INTEGER NOT NULL,
                    min_date TEXT,
                    max_date TEXT,
                    row_count INTEGER NOT NULL,
                    days_since_last_bar INTEGER,
                    is_stale INTEGER NOT NULL,
                    validation_passed INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS fundamentals_snapshots (
                    symbol TEXT PRIMARY KEY,
                    company_name TEXT,
                    sector TEXT,
                    industry TEXT,
                    market_cap REAL,
                    reporting_period TEXT,
                    source TEXT NOT NULL,
                    retrieval_timestamp TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS news_articles (
                    article_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT,
                    source_name TEXT NOT NULL,
                    url TEXT,
                    published_at TEXT NOT NULL,
                    retrieval_timestamp TEXT NOT NULL,
                    sentiment_label TEXT NOT NULL,
                    sentiment_score REAL NOT NULL,
                    confidence REAL NOT NULL,
                    event_type TEXT NOT NULL,
                    importance REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_registry (
                    model_id TEXT PRIMARY KEY,
                    horizon INTEGER NOT NULL,
                    model_family TEXT NOT NULL,
                    feature_version TEXT NOT NULL,
                    trained_at TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    artifact_path TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS portfolio_holdings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL UNIQUE,
                    quantity REAL NOT NULL,
                    avg_buy_price REAL NOT NULL,
                    purchase_date TEXT NOT NULL,
                    transaction_cost REAL NOT NULL DEFAULT 0.0,
                    notes TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS portfolio_transactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    price REAL NOT NULL,
                    txn_date TEXT NOT NULL,
                    transaction_cost REAL NOT NULL DEFAULT 0.0,
                    realized_pnl REAL DEFAULT 0.0,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS backtest_runs (
                    backtest_id TEXT PRIMARY KEY,
                    strategy_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL
                );
                """
            )

    def get_processed_symbol_path(self, symbol: str) -> Path:
        safe_sym = symbol.upper().replace("^", "IDX_")
        return self.market_processed_dir / f"{safe_sym}.parquet"

    def write_processed_symbol_parquet(self, df: pd.DataFrame, symbol: str) -> Path:
        """Persist a validated, schema-aligned processed OHLCV Parquet file for a symbol."""
        out = df.copy()
        for col in PROCESSED_OHLCV_COLUMNS:
            if col not in out.columns:
                out[col] = pd.NA
        out = out[list(PROCESSED_OHLCV_COLUMNS)].sort_values("date").reset_index(drop=True)

        float_cols = (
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
        )
        for col in float_cols:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        out["is_official_source"] = out["is_official_source"].astype(bool)

        out_path = self.get_processed_symbol_path(symbol)
        out.to_parquet(out_path, index=False)
        return out_path

    def load_symbol_ohlcv(self, symbol: str) -> pd.DataFrame:
        """Load processed OHLCV Parquet for a single symbol without loading the full market."""
        p = self.get_processed_symbol_path(symbol)
        if not p.exists():
            return pd.DataFrame()
        return pd.read_parquet(p)

    def list_available_symbols(self, include_indices: bool = False) -> list[str]:
        """List symbols currently stored in processed market_data Parquet."""
        symbols: list[str] = []
        for p in sorted(self.market_processed_dir.glob("*.parquet")):
            stem = p.stem
            if stem.startswith("IDX_"):
                if include_indices:
                    symbols.append("^" + stem[4:])
            else:
                symbols.append(stem)
        return symbols

    def load_all_symbol_frames(self, include_indices: bool = True) -> dict[str, pd.DataFrame]:
        """Load per-symbol processed OHLCV DataFrames keyed by canonical symbol."""
        frames: dict[str, pd.DataFrame] = {}
        for sym in self.list_available_symbols(include_indices=include_indices):
            df = self.load_symbol_ohlcv(sym)
            if not df.empty:
                frames[sym] = df
        return frames

    def refresh_duckdb_views(self) -> dict[str, int]:
        """Register Parquet datasets as DuckDB analytical views and return row counts."""
        universe_parquet = self.processed_dir / "universe" / "nse_eq_universe.parquet"
        market_glob = (self.market_processed_dir / "*.parquet").as_posix()
        feature_glob = (self.features_dir / "by_symbol" / "*.parquet").as_posix()

        counts: dict[str, int] = {
            "universe_rows": 0,
            "market_rows": 0,
            "distinct_symbols": 0,
            "feature_rows": 0,
        }
        with duckdb.connect(str(self.duckdb_path)) as con:
            if universe_parquet.exists():
                con.execute(
                    f"""
                    CREATE OR REPLACE VIEW v_nse_universe AS
                    SELECT * FROM read_parquet('{universe_parquet.as_posix()}');
                    """
                )
                counts["universe_rows"] = int(
                    con.execute("SELECT COUNT(*) FROM v_nse_universe").fetchone()[0]
                )

            parquet_files = list(self.market_processed_dir.glob("*.parquet"))
            if parquet_files:
                con.execute(
                    f"""
                    CREATE OR REPLACE VIEW v_daily_ohlcv AS
                    SELECT * FROM read_parquet('{market_glob}', union_by_name=true);
                    """
                )
                row = con.execute(
                    "SELECT COUNT(*), COUNT(DISTINCT symbol) FROM v_daily_ohlcv"
                ).fetchone()
                counts["market_rows"] = int(row[0])
                counts["distinct_symbols"] = int(row[1])

            feature_files = list((self.features_dir / "by_symbol").glob("*.parquet"))
            if feature_files:
                con.execute(
                    f"""
                    CREATE OR REPLACE VIEW v_features AS
                    SELECT * FROM read_parquet('{feature_glob}', union_by_name=true);
                    """
                )
                counts["feature_rows"] = int(
                    con.execute("SELECT COUNT(*) FROM v_features").fetchone()[0]
                )
        return counts

    def query_duckdb(self, sql: str) -> pd.DataFrame:
        """Execute an analytical SQL query against DuckDB."""
        if not self.duckdb_path.exists():
            return pd.DataFrame()
        with duckdb.connect(str(self.duckdb_path), read_only=True) as con:
            return con.execute(sql).df()

    def save_json_record(self, table: str, key_col: str, key_val: str, payload: dict[str, Any]) -> None:
        """Generic helper for reading/writing JSON snapshots when needed."""
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(
                f"DELETE FROM {table} WHERE {key_col} = ?",  # noqa: S608
                (key_val,),
            )
            cols = ", ".join(payload.keys())
            placeholders = ", ".join("?" for _ in payload)
            conn.execute(
                f"INSERT INTO {table} ({cols}) VALUES ({placeholders})",  # noqa: S608
                tuple(payload.values()),
            )

    def record_ingestion_run(
        self,
        run_id: str,
        started_at: str,
        completed_at: str,
        mode: str,
        symbols_requested: int,
        symbols_succeeded: int,
        status: str,
        attempts: list[IngestionAttempt],
        summaries: list[SymbolValidationSummary],
    ) -> None:
        """Log run metadata, provider attempts, and per-symbol freshness in SQLite."""
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO ingestion_runs
                (run_id, started_at, completed_at, mode, symbols_requested, symbols_succeeded, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, started_at, completed_at, mode, symbols_requested, symbols_succeeded, status),
            )
            if attempts:
                conn.executemany(
                    """
                    INSERT INTO ingestion_attempts
                    (run_id, symbol, provider, is_official_source, status, rows_fetched, error_message, retrieval_timestamp, duration_ms)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            run_id,
                            a.symbol,
                            a.provider,
                            1 if a.is_official_source else 0,
                            a.status,
                            a.rows_fetched,
                            a.error_message,
                            a.retrieval_timestamp,
                            a.duration_ms,
                        )
                        for a in attempts
                    ],
                )
            if summaries:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO data_freshness
                    (symbol, source, is_official_source, min_date, max_date, row_count, days_since_last_bar, is_stale, validation_passed, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            s.symbol,
                            s.source,
                            1 if s.is_official_source else 0,
                            s.min_date,
                            s.max_date,
                            s.row_count,
                            s.days_since_last_bar,
                            1 if s.is_stale else 0,
                            1 if s.passed else 0,
                            completed_at,
                        )
                        for s in summaries
                    ],
                )

    def load_freshness_records(self) -> list[dict[str, Any]]:
        """Return latest per-symbol freshness records from SQLite."""
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM data_freshness ORDER BY symbol").fetchall()
            return [dict(r) for r in rows]

    def load_ingestion_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM ingestion_runs ORDER BY started_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def load_ingestion_attempts(self, limit: int = 100) -> list[dict[str, Any]]:
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM ingestion_attempts ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]
