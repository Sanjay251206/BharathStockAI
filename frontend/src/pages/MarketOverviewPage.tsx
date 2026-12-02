import React, { useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, fmtInr, fmtPct } from "../api/client";
import { Card, ErrorBox, LoadingBox, RecBadge, StatTile } from "../components/Ui";
import { PageId } from "../types/api";

export const MarketOverviewPage: React.FC<{
  onSelectStock: (sym: string, page?: PageId) => void;
}> = ({ onSelectStock }) => {
  const [data, setData] = useState<any>(null);
  const [err, setErr] = useState<string>("");

  useEffect(() => {
    api.marketOverview().then(setData).catch((e) => setErr(e.message));
  }, []);

  if (err) return <ErrorBox message={err} />;
  if (!data) return <LoadingBox />;

  const nifty = data.indices?.find((i: any) => i.symbol === "^NSEI") || data.indices?.[0];
  const bankNifty = data.indices?.find((i: any) => i.symbol === "^NSEBANK");
  const regime = data.regime || {};
  const breadth = data.breadth || {};

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <h1 className="text-xl font-bold tracking-tight">Market Overview</h1>
          <p className="text-xs text-slate-500">
            Benchmark indices, market breadth, sector momentum, and rule + GMM regime detection
          </p>
        </div>
        {nifty?.as_of_date && (
          <span className="rounded-md border border-slate-200 bg-white px-2.5 py-1 font-mono text-xs text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300">
            Data as of {nifty.as_of_date}
          </span>
        )}
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <StatTile
          label={nifty?.name || "NIFTY 50"}
          value={nifty ? nifty.close.toLocaleString("en-IN") : "Unavailable"}
          sub={nifty ? `1D: ${fmtPct(nifty.change_1d_pct)} • 20D: ${fmtPct(nifty.change_20d_pct)}` : "Ingest ^NSEI to populate"}
          tone={(nifty?.change_1d_pct ?? 0) >= 0 ? "pos" : "neg"}
        />
        <StatTile
          label={bankNifty?.name || "NIFTY BANK"}
          value={bankNifty ? bankNifty.close.toLocaleString("en-IN") : "Unavailable"}
          sub={bankNifty ? `1D: ${fmtPct(bankNifty.change_1d_pct)} • 20D: ${fmtPct(bankNifty.change_20d_pct)}` : "Ingest ^NSEBANK to populate"}
          tone={(bankNifty?.change_1d_pct ?? 0) >= 0 ? "pos" : "neg"}
        />
        <StatTile
          label="Market Regime"
          value={`${regime.trend_regime || "Unknown"} / ${regime.risk_appetite || "Neutral"}`}
          sub={`${regime.volatility_regime || ""} • Score: ${regime.regime_score ?? "N/A"}/100`}
          tone={regime.risk_appetite === "Risk-On" ? "pos" : regime.risk_appetite === "Risk-Off" ? "neg" : "warn"}
        />
        <StatTile
          label="Universe Breadth (1D)"
          value={`${breadth.advancers ?? 0} Adv / ${breadth.decliners ?? 0} Dec`}
          sub={`A/D Ratio: ${breadth.advance_decline_ratio ?? "N/A"} across ${breadth.total ?? 0} stocks`}
          tone={(breadth.advancers ?? 0) >= (breadth.decliners ?? 0) ? "pos" : "neg"}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card
          title="NIFTY 50 Trajectory (180 Sessions)"
          subtitle={nifty ? `Latest close: ${nifty.close.toLocaleString("en-IN")}` : "No benchmark data"}
          className="lg:col-span-2"
        >
          {nifty?.history?.length ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={nifty.history}>
                  <defs>
                    <linearGradient id="niftyGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#6366f1" stopOpacity={0.35} />
                      <stop offset="95%" stopColor="#6366f1" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                  <XAxis dataKey="date" tick={{ fontSize: 10 }} minTickGap={30} />
                  <YAxis domain={["auto", "auto"]} tick={{ fontSize: 10 }} width={60} />
                  <Tooltip />
                  <Area type="monotone" dataKey="close" stroke="#6366f1" strokeWidth={2} fill="url(#niftyGrad)" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="py-12 text-center text-xs text-slate-500">Run data ingestion to load NIFTY 50 history.</div>
          )}
        </Card>

        <Card title="Regime Diagnosis" subtitle={`GMM State: ${regime.statistical_state || "N/A"}`}>
          <ul className="space-y-2 text-xs text-slate-600 dark:text-slate-300">
            {(regime.explanation || []).map((e: string, idx: number) => (
              <li key={idx} className="rounded-lg bg-slate-50 p-2 dark:bg-slate-800/60">
                {e}
              </li>
            ))}
          </ul>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card title="Sector Performance (20-Session Avg Return)" subtitle="Grouped by cached secondary industry sectors">
          {data.sector_performance?.length ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.sector_performance} layout="vertical" margin={{ left: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                  <XAxis type="number" tickFormatter={(v) => `${(v * 100).toFixed(1)}%`} tick={{ fontSize: 10 }} />
                  <YAxis type="category" dataKey="sector" width={135} tick={{ fontSize: 10 }} />
                  <Tooltip formatter={(v: any) => fmtPct(Number(v))} />
                  <Bar dataKey="avg_ret_20d" fill="#6366f1" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="py-12 text-center text-xs text-slate-500">No sector classification data cached yet.</div>
          )}
        </Card>

        <Card title="Top Movers (Latest Session)">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <div className="mb-2 text-xs font-semibold text-emerald-500">Top Gainers</div>
              <div className="space-y-1.5">
                {(data.top_gainers || []).map((s: any) => (
                  <button
                    key={s.symbol}
                    onClick={() => onSelectStock(s.symbol, "deep")}
                    className="flex w-full items-center justify-between rounded-lg border border-slate-200 px-2.5 py-1.5 text-left text-xs hover:border-indigo-500 dark:border-slate-800"
                  >
                    <span className="font-mono font-semibold">{s.symbol}</span>
                    <span className="tabular-nums text-slate-500">{fmtInr(s.current_price)}</span>
                    <span className="font-semibold tabular-nums text-emerald-500">{fmtPct(s.ret_1d)}</span>
                  </button>
                ))}
              </div>
            </div>
            <div>
              <div className="mb-2 text-xs font-semibold text-rose-500">Top Decliners</div>
              <div className="space-y-1.5">
                {(data.top_losers || []).map((s: any) => (
                  <button
                    key={s.symbol}
                    onClick={() => onSelectStock(s.symbol, "deep")}
                    className="flex w-full items-center justify-between rounded-lg border border-slate-200 px-2.5 py-1.5 text-left text-xs hover:border-indigo-500 dark:border-slate-800"
                  >
                    <span className="font-mono font-semibold">{s.symbol}</span>
                    <span className="tabular-nums text-slate-500">{fmtInr(s.current_price)}</span>
                    <span className="font-semibold tabular-nums text-rose-500">{fmtPct(s.ret_1d)}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        </Card>
      </div>

      <Card title="Latest Market News & Corporate Announcements" subtitle="Real retrieved headlines with timestamps & sentiment">
        {data.market_news?.length ? (
          <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
            {data.market_news.map((n: any) => (
              <div
                key={n.article_id}
                className="flex flex-col justify-between rounded-lg border border-slate-200 p-3 text-xs dark:border-slate-800"
              >
                <div>
                  <div className="mb-1 flex items-center justify-between gap-2">
                    <span className="font-mono font-semibold text-indigo-500">{n.symbol}</span>
                    <span className="text-[10px] text-slate-400">
                      {n.source_name} • {String(n.published_at).slice(0, 10)}
                    </span>
                  </div>
                  <div className="font-medium text-slate-800 dark:text-slate-100">{n.title}</div>
                </div>
                <div className="mt-2 flex items-center justify-between text-[11px]">
                  <span
                    className={`rounded px-1.5 py-0.5 font-medium ${
                      n.sentiment_label === "positive"
                        ? "bg-emerald-500/15 text-emerald-500"
                        : n.sentiment_label === "negative"
                        ? "bg-rose-500/15 text-rose-500"
                        : "bg-slate-500/15 text-slate-400"
                    }`}
                  >
                    {n.sentiment_label} • {n.event_type.replace(/_/g, " ")}
                  </span>
                  {n.url && (
                    <a href={n.url} target="_blank" rel="noreferrer" className="text-indigo-500 hover:underline">
                      Source
                    </a>
                  )}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="py-6 text-center text-xs text-slate-500">No news articles cached yet.</div>
        )}
      </Card>
    </div>
  );
};
