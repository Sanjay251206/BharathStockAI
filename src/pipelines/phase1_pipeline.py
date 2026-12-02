"""Phase 1 Data Infrastructure Pipeline Runner.

Executes:
1. NSE security-universe discovery (EQUITY_L.csv -> Parquet).
2. Sample (or full) NSE equity + NIFTY 50 historical OHLCV ingestion.
3. Corporate action retrieval & explicit price adjustment processing.
4. Data validation across schema, OHLC consistency, temporal integrity, and freshness.
5. Processed Parquet writing + DuckDB view registration + SQLite audit logging.
6. Generation of Data Quality, Missing-Data, Freshness, and Source Reliability reports.
"""

from __future__ import annotations

import argparse
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from src.data_ingestion.corporate_actions import (
    CorporateActionProcessor,
    apply_corporate_action_adjustments,
)
from src.data_ingestion.market_data_loader import HistoricalMarketDataLoader, IngestionAttempt
from src.data_ingestion.nse_client import NSEClient
from src.data_ingestion.universe_loader import SecurityUniverseManager
from src.data_validation.reports import generate_governance_reports
from src.data_validation.validator import DataValidator, SymbolValidationSummary
from src.preprocessing.storage import StorageManager
from src.utils.config import AppConfig, load_config
from src.utils.logging_config import setup_logging


def run_phase1_pipeline(
    config: AppConfig,
    symbols: list[str] | None = None,
    lookback_years: int | None = None,
    pilot_mode: bool = True,
    prefer_nse_official: bool = True,
    include_benchmarks: bool = True,
    end_date_override: date | None = None,
) -> dict[str, Any]:
    """Execute the complete Phase 1 data infrastructure pipeline."""
    logger = setup_logging(config.resolve_path(config.paths.logs))
    run_started = datetime.now(timezone.utc)
    run_id = run_started.strftime("phase1_%Y%m%dT%H%M%SZ")
    logger.info("Starting BharatStock AI Phase 1 pipeline (run_id=%s)", run_id)

    nse_client = NSEClient(config.ingestion)
    universe_mgr = SecurityUniverseManager(config, client=nse_client)
    market_loader = HistoricalMarketDataLoader(config, nse_client=nse_client)
    ca_processor = CorporateActionProcessor(config, client=nse_client)
    validator = DataValidator(config.validation)
    storage = StorageManager(config)

    # Step 1: Security universe
    universe_df, universe_meta = universe_mgr.load_universe(
        prefer_live=prefer_nse_official,
        pilot_only=pilot_mode and symbols is None,
    )

    if symbols:
        target_symbols = [s.strip().upper() for s in symbols if s.strip()]
    elif pilot_mode and config.universe.pilot_symbols:
        eligible_set = set(universe_df["symbol"].tolist())
        target_symbols = [s.upper() for s in config.universe.pilot_symbols if s.upper() in eligible_set]
        if not target_symbols:
            target_symbols = [s.upper() for s in config.universe.pilot_symbols]
    else:
        target_symbols = universe_df["symbol"].tolist()

    years = lookback_years or config.ingestion.default_lookback_years
    end_dt = end_date_override or datetime.now(timezone.utc).date()
    start_dt = end_dt - timedelta(days=365 * years)

    all_attempts: list[IngestionAttempt] = []
    summaries: list[SymbolValidationSummary] = []

    # Step 2-5: Ingest, process corporate actions, validate, and store processed Parquet
    for sym in target_symbols:
        logger.info("Ingesting %s (%s to %s)", sym, start_dt.isoformat(), end_dt.isoformat())
        raw_df, attempts = market_loader.ingest_symbol(
            symbol=sym,
            start_date=start_dt,
            end_date=end_dt,
            is_index=False,
            prefer_nse_official=prefer_nse_official,
        )
        all_attempts.extend(attempts)

        actions_df = None
        if not raw_df.empty and prefer_nse_official:
            actions_df = ca_processor.fetch_for_symbol(sym, start_date=start_dt, end_date=end_dt)

        processed_df = apply_corporate_action_adjustments(raw_df, actions_df=actions_df)
        summary = validator.validate_symbol(
            processed_df,
            symbol=sym,
            actions_df=actions_df,
            reference_date=end_dt,
        )
        summaries.append(summary)

        if not processed_df.empty:
            storage.write_processed_symbol_parquet(processed_df, symbol=sym)

    if include_benchmarks:
        for bench in config.universe.benchmark_indices:
            logger.info("Ingesting benchmark index %s (%s)", bench.symbol, bench.name)
            raw_df, attempts = market_loader.ingest_symbol(
                symbol=bench.symbol,
                start_date=start_dt,
                end_date=end_dt,
                is_index=True,
                prefer_nse_official=False,
            )
            all_attempts.extend(attempts)
            processed_df = apply_corporate_action_adjustments(raw_df)
            summary = validator.validate_symbol(
                processed_df,
                symbol=bench.symbol,
                reference_date=end_dt,
            )
            summaries.append(summary)
            if not processed_df.empty:
                storage.write_processed_symbol_parquet(processed_df, symbol=bench.symbol)

    duckdb_counts = storage.refresh_duckdb_views()
    completed_ts = datetime.now(timezone.utc).isoformat()
    succeeded_count = sum(1 for s in summaries if s.row_count > 0)
    run_status = "completed" if succeeded_count == len(summaries) else "completed_with_gaps"

    storage.record_ingestion_run(
        run_id=run_id,
        started_at=run_started.isoformat(),
        completed_at=completed_ts,
        mode="pilot" if pilot_mode else "full",
        symbols_requested=len(summaries),
        symbols_succeeded=succeeded_count,
        status=run_status,
        attempts=all_attempts,
        summaries=summaries,
    )

    report_paths = generate_governance_reports(
        reports_dir=config.resolve_path(config.paths.reports),
        run_id=run_id,
        universe_meta=universe_meta,
        summaries=summaries,
        attempts=all_attempts,
        duckdb_counts=duckdb_counts,
    )

    logger.info("Phase 1 pipeline finished (%s). Reports written to %s", run_status, config.paths.reports)
    return {
        "run_id": run_id,
        "status": run_status,
        "universe_meta": universe_meta,
        "duckdb_counts": duckdb_counts,
        "summaries": summaries,
        "report_paths": report_paths,
    }


def _print_cli_summary(result: dict[str, Any]) -> None:
    console = Console()
    console.print(f"\n[bold cyan]BharatStock AI — Phase 1 Pipeline ({result['run_id']})[/bold cyan]")
    console.print(
        f"Universe Source: [bold]{result['universe_meta']['source']}[/bold] | "
        f"Eligible EQ: {result['universe_meta']['eligible_records']} / {result['universe_meta']['total_records']}"
    )
    console.print(
        f"DuckDB Views: {result['duckdb_counts']['market_rows']} market rows across "
        f"{result['duckdb_counts']['distinct_symbols']} symbols\n"
    )

    table = Table(title="Symbol Validation Summary")
    table.add_column("Symbol", style="bold")
    table.add_column("Source")
    table.add_column("Rows", justify="right")
    table.add_column("Date Range")
    table.add_column("Status")

    for s in result["summaries"]:
        status_str = "[green]PASS[/green]" if s.passed else "[red]FAIL[/red]"
        if s.row_count == 0:
            status_str = "[red]NO DATA[/red]"
        elif s.is_stale and s.passed:
            status_str = "[yellow]PASS (STALE)[/yellow]"
        table.add_row(
            s.symbol,
            s.source,
            str(s.row_count),
            f"{s.min_date or '-'} -> {s.max_date or '-'}",
            status_str,
        )
    console.print(table)
    console.print("\n[bold]Generated Reports:[/bold]")
    for k, v in result["report_paths"].items():
        console.print(f"  - {k}: {v}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BharatStock AI Phase 1 Data Infrastructure Pipeline")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML settings file")
    parser.add_argument("--symbols", nargs="*", default=None, help="Optional explicit list of NSE symbols")
    parser.add_argument("--full-universe", action="store_true", help="Run on full eligible EQ universe (slow)")
    parser.add_argument("--years", type=int, default=None, help="Historical lookback years")
    parser.add_argument(
        "--skip-nse-official",
        action="store_true",
        help="Skip live NSE historical API calls and test secondary adapter directly",
    )
    parser.add_argument("--no-benchmarks", action="store_true", help="Skip benchmark index ingestion")
    args = parser.parse_args()

    cfg = load_config(config_path=args.config)
    result = run_phase1_pipeline(
        config=cfg,
        symbols=args.symbols,
        lookback_years=args.years,
        pilot_mode=not args.full_universe,
        prefer_nse_official=not args.skip_nse_official,
        include_benchmarks=not args.no_benchmarks,
    )
    _print_cli_summary(result)


if __name__ == "__main__":
    main()
