"""Data governance report generators for BharatStock AI Phase 1.

Produces four distinct, auditable reports (both JSON and Markdown):
1. Data Quality Report
2. Missing-Data Report
3. Data Freshness Monitor
4. Source Reliability Report
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data_ingestion.market_data_loader import IngestionAttempt
from src.data_validation.validator import SymbolValidationSummary


def _write_json_and_md(reports_dir: Path, stem: str, payload: dict[str, Any], md_text: str) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / f"{stem}.json"
    md_path = reports_dir / f"{stem}.md"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    return json_path, md_path


def generate_governance_reports(
    reports_dir: Path,
    run_id: str,
    universe_meta: dict[str, str],
    summaries: list[SymbolValidationSummary],
    attempts: list[IngestionAttempt],
    duckdb_counts: dict[str, int],
) -> dict[str, str]:
    """Generate all four Phase 1 governance reports and return their file paths."""
    generated_at = datetime.now(timezone.utc).isoformat()
    output_paths: dict[str, str] = {}

    # 1. Data Quality Report
    passed_count = sum(1 for s in summaries if s.passed)
    quality_payload = {
        "run_id": run_id,
        "generated_at": generated_at,
        "universe_meta": universe_meta,
        "duckdb_counts": duckdb_counts,
        "symbols_total": len(summaries),
        "symbols_passed": passed_count,
        "symbols_failed": len(summaries) - passed_count,
        "symbols": [s.to_dict() for s in summaries],
    }
    q_lines = [
        "# BharatStock AI — Data Quality Report",
        "",
        f"- **Run ID**: `{run_id}`",
        f"- **Generated (UTC)**: `{generated_at}`",
        f"- **Universe Source**: `{universe_meta.get('source', 'unknown')}` "
        f"(Eligible EQ symbols: {universe_meta.get('eligible_records', '0')} / {universe_meta.get('total_records', '0')})",
        f"- **DuckDB Market Rows**: {duckdb_counts.get('market_rows', 0)} across {duckdb_counts.get('distinct_symbols', 0)} symbol(s)",
        f"- **Validation Pass Rate**: {passed_count}/{len(summaries)}",
        "",
        "| Symbol | Source | Official? | Rows | Date Range | Dupes | OHLC Bad | Non-Pos | Jumps | Passed |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for s in summaries:
        q_lines.append(
            f"| {s.symbol} | `{s.source}` | {'Yes' if s.is_official_source else 'No (Secondary)'} | "
            f"{s.row_count} | {s.min_date or '-'} to {s.max_date or '-'} | "
            f"{s.duplicate_dates} | {s.ohlc_inconsistent_rows} | {s.non_positive_price_rows} | "
            f"{s.unexplained_jump_rows} | {'PASS' if s.passed else 'FAIL'} |"
        )
    issues_present = [s for s in summaries if s.issues]
    if issues_present:
        q_lines.extend(["", "## Detailed Findings"])
        for s in issues_present:
            for issue in s.issues:
                samples = f" (samples: {', '.join(issue.sample_dates)})" if issue.sample_dates else ""
                q_lines.append(
                    f"- **{s.symbol}** [{issue.severity.upper()}] `{issue.check_name}`: {issue.message}{samples}"
                )
    q_json, q_md = _write_json_and_md(reports_dir, "data_quality_report", quality_payload, "\n".join(q_lines) + "\n")
    output_paths["data_quality_json"] = str(q_json)
    output_paths["data_quality_md"] = str(q_md)

    # 2. Missing-Data Report
    missing_rows = [
        {
            "symbol": s.symbol,
            "row_count": s.row_count,
            "missing_ohlc_rows": s.missing_ohlc_rows,
            "missing_volume_rows": s.missing_volume_rows,
            "missing_delivery_rows": s.missing_delivery_rows,
            "calendar_gap_warnings": s.calendar_gap_warnings,
            "max_calendar_gap_days": s.max_calendar_gap_days,
        }
        for s in summaries
    ]
    missing_payload = {"run_id": run_id, "generated_at": generated_at, "symbols": missing_rows}
    m_lines = [
        "# BharatStock AI — Missing-Data Report",
        "",
        f"- **Run ID**: `{run_id}`",
        f"- **Generated (UTC)**: `{generated_at}`",
        "",
        "| Symbol | Rows | Missing OHLC | Missing Volume | Missing Delivery | Gap Warnings (>7d) | Max Gap (d) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in missing_rows:
        m_lines.append(
            f"| {r['symbol']} | {r['row_count']} | {r['missing_ohlc_rows']} | "
            f"{r['missing_volume_rows']} | {r['missing_delivery_rows']} | "
            f"{r['calendar_gap_warnings']} | {r['max_calendar_gap_days']} |"
        )
    m_json, m_md = _write_json_and_md(reports_dir, "missing_data_report", missing_payload, "\n".join(m_lines) + "\n")
    output_paths["missing_data_json"] = str(m_json)
    output_paths["missing_data_md"] = str(m_md)

    # 3. Data Freshness Monitor
    fresh_rows = [
        {
            "symbol": s.symbol,
            "source": s.source,
            "max_date": s.max_date,
            "days_since_last_bar": s.days_since_last_bar,
            "is_stale": s.is_stale,
        }
        for s in summaries
    ]
    fresh_payload = {
        "run_id": run_id,
        "generated_at": generated_at,
        "stale_count": sum(1 for r in fresh_rows if r["is_stale"]),
        "symbols": fresh_rows,
    }
    f_lines = [
        "# BharatStock AI — Data Freshness Monitor",
        "",
        f"- **Run ID**: `{run_id}`",
        f"- **Generated (UTC)**: `{generated_at}`",
        f"- **Stale Symbols**: {fresh_payload['stale_count']}/{len(fresh_rows)}",
        "",
        "| Symbol | Source | Latest Bar Date | Age (Days) | Status |",
        "|---|---|---|---:|---|",
    ]
    for r in fresh_rows:
        status_label = "STALE" if r["is_stale"] else "FRESH"
        age = str(r["days_since_last_bar"]) if r["days_since_last_bar"] is not None else "N/A"
        f_lines.append(
            f"| {r['symbol']} | `{r['source']}` | {r['max_date'] or 'N/A'} | {age} | {status_label} |"
        )
    f_json, f_md = _write_json_and_md(reports_dir, "data_freshness_report", fresh_payload, "\n".join(f_lines) + "\n")
    output_paths["data_freshness_json"] = str(f_json)
    output_paths["data_freshness_md"] = str(f_md)

    # 4. Source Reliability Report
    by_provider: dict[str, list[IngestionAttempt]] = defaultdict(list)
    for a in attempts:
        by_provider[a.provider].append(a)

    provider_stats = []
    for provider, items in sorted(by_provider.items()):
        ok = sum(1 for i in items if i.status == "success")
        empty = sum(1 for i in items if i.status == "empty")
        failed = sum(1 for i in items if i.status == "failed")
        avg_ms = round(sum(i.duration_ms for i in items) / len(items), 2)
        provider_stats.append(
            {
                "provider": provider,
                "is_official_source": items[0].is_official_source,
                "attempts": len(items),
                "succeeded": ok,
                "empty": empty,
                "failed": failed,
                "success_rate": round(ok / len(items), 4),
                "avg_duration_ms": avg_ms,
                "sample_errors": [i.error_message for i in items if i.error_message][:5],
            }
        )

    rel_payload = {
        "run_id": run_id,
        "generated_at": generated_at,
        "providers": provider_stats,
        "attempts": [a.__dict__ for a in attempts],
    }
    r_lines = [
        "# BharatStock AI — Source Reliability Report",
        "",
        f"- **Run ID**: `{run_id}`",
        f"- **Generated (UTC)**: `{generated_at}`",
        "",
        "| Provider | Official? | Attempts | Succeeded | Empty | Failed | Success Rate | Avg Latency (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in provider_stats:
        r_lines.append(
            f"| `{p['provider']}` | {'Yes' if p['is_official_source'] else 'No'} | "
            f"{p['attempts']} | {p['succeeded']} | {p['empty']} | {p['failed']} | "
            f"{p['success_rate']:.1%} | {p['avg_duration_ms']} |"
        )
    if any(p["sample_errors"] for p in provider_stats):
        r_lines.extend(["", "## Sample Provider Errors"])
        for p in provider_stats:
            for err in p["sample_errors"]:
                r_lines.append(f"- `{p['provider']}`: {err}")
    r_json, r_md = _write_json_and_md(
        reports_dir, "source_reliability_report", rel_payload, "\n".join(r_lines) + "\n"
    )
    output_paths["source_reliability_json"] = str(r_json)
    output_paths["source_reliability_md"] = str(r_md)

    return output_paths
