import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import { Card, ErrorBox, LoadingBox, StatTile } from "../components/Ui";

export const DataQualityPage: React.FC = () => {
  const [data, setData] = useState<any>(null);
  const [err, setErr] = useState("");
  const [msg, setMsg] = useState("");

  useEffect(() => {
    api.dataQuality().then(setData).catch((e) => setErr(e.message));
  }, []);

  const triggerRefresh = async () => {
    const res = await api.refreshData({ fetch_fundamentals: true, fetch_news: true, train_models: false });
    setMsg(res.message || res.status);
  };

  if (err) return <ErrorBox message={err} />;
  if (!data) return <LoadingBox />;

  const freshness = data.freshness || [];
  const passed = freshness.filter((f: any) => f.validation_passed).length;
  const stale = freshness.filter((f: any) => f.is_stale).length;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-bold tracking-tight">Data Quality, Provenance & Freshness</h1>
          <p className="text-xs text-slate-500">
            Explicit source attribution, OHLC integrity checks, missing data, and ingestion audit logs
          </p>
        </div>
        <div className="flex items-center gap-2">
          {msg && <span className="text-xs text-indigo-500">{msg}</span>}
          <button
            onClick={triggerRefresh}
            className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
          >
            Incremental Data Refresh
          </button>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <StatTile label="DuckDB Market Rows" value={data.duckdb_views?.market_rows ?? 0} sub={`${data.duckdb_views?.distinct_symbols ?? 0} symbols`} />
        <StatTile label="Feature Rows" value={data.duckdb_views?.feature_rows ?? 0} sub="DuckDB v_features" />
        <StatTile label="Validation Passed" value={`${passed} / ${freshness.length}`} tone={passed === freshness.length ? "pos" : "warn"} />
        <StatTile label="Stale Symbols" value={stale} tone={stale === 0 ? "pos" : "warn"} />
      </div>

      <Card title="Per-Symbol Data Freshness & Source Provenance">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800">
                <th className="py-2">Symbol</th>
                <th className="py-2">Source</th>
                <th className="py-2">Official?</th>
                <th className="py-2">Rows</th>
                <th className="py-2">Date Range</th>
                <th className="py-2">Age (d)</th>
                <th className="py-2">Validation</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {freshness.map((f: any) => (
                <tr key={f.symbol}>
                  <td className="py-2 font-mono font-semibold">{f.symbol}</td>
                  <td className="py-2 font-mono text-[11px]">{f.source}</td>
                  <td className="py-2">{f.is_official_source ? "Official" : "Secondary"}</td>
                  <td className="py-2 tabular-nums">{f.row_count}</td>
                  <td className="py-2 tabular-nums">{f.min_date} → {f.max_date}</td>
                  <td className="py-2 tabular-nums">{f.days_since_last_bar}</td>
                  <td className="py-2">
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                        f.validation_passed ? "bg-emerald-500/15 text-emerald-500" : "bg-rose-500/15 text-rose-500"
                      }`}
                    >
                      {f.validation_passed ? (f.is_stale ? "PASS (STALE)" : "PASS") : "FAIL"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card title="Recent Provider Attempts & Failures">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800">
                <th className="py-1.5">Symbol</th>
                <th className="py-1.5">Provider</th>
                <th className="py-1.5">Status</th>
                <th className="py-1.5">Rows</th>
                <th className="py-1.5">Latency (ms)</th>
                <th className="py-1.5">Error</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {(data.attempts || []).slice(0, 20).map((a: any) => (
                <tr key={a.id}>
                  <td className="py-1.5 font-mono">{a.symbol}</td>
                  <td className="py-1.5 font-mono text-[11px]">{a.provider}</td>
                  <td className="py-1.5">{a.status}</td>
                  <td className="py-1.5 tabular-nums">{a.rows_fetched}</td>
                  <td className="py-1.5 tabular-nums">{a.duration_ms}</td>
                  <td className="max-w-xs truncate py-1.5 text-[11px] text-rose-400">{a.error_message || "-"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
};
