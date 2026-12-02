import React, { useEffect, useState } from "react";
import { api, fmtCompact, fmtNum, fmtPct } from "../api/client";
import { Card, ErrorBox, LoadingBox, StatTile } from "../components/Ui";

export const FundamentalsPage: React.FC<{ symbol: string }> = ({ symbol }) => {
  const [detail, setDetail] = useState<any>(null);
  const [err, setErr] = useState("");
  const [loadingLive, setLoadingLive] = useState(false);

  const load = (live = false) => {
    if (live) setLoadingLive(true);
    else setDetail(null);
    api
      .stockDetail(symbol, live)
      .then(setDetail)
      .catch((e) => setErr(e.message))
      .finally(() => setLoadingLive(false));
  };

  useEffect(() => {
    load(false);
  }, [symbol]);

  if (err) return <ErrorBox message={err} />;
  if (!detail) return <LoadingBox />;

  const f = detail.fundamental || {};
  const bq = f.business_quality || {};
  const g = f.growth || {};
  const p = f.profitability || {};
  const h = f.financial_health || {};
  const v = f.valuation || {};
  const sc = f.scores || {};

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-bold tracking-tight">Fundamental Analysis — {symbol}</h1>
          <p className="text-xs text-slate-500">
            Reporting Period: {f.reporting_period || "N/A"} • Source: {f.source || "N/A"} • Coverage: {sc.coverage_pct ?? 0}%
          </p>
        </div>
        <button
          onClick={() => load(true)}
          disabled={loadingLive}
          className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
        >
          {loadingLive ? "Fetching..." : "Refresh Fundamentals"}
        </button>
      </div>

      {!f.available ? (
        <Card title="Fundamentals Not Cached">
          <p className="text-xs text-slate-500">{f.reason || "Click Refresh Fundamentals to retrieve available secondary financial statements."}</p>
        </Card>
      ) : (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
            <StatTile label="Fundamental Score" value={sc.fundamental_score ?? "N/A"} sub={`Coverage ${sc.coverage_pct}%`} />
            <StatTile label="ROE / ROCE" value={`${fmtPct(p.roe, 1)} / ${fmtPct(p.roce, 1)}`} sub={`Net Margin ${fmtPct(p.net_margin, 1)}`} />
            <StatTile label="Revenue / Profit YoY" value={`${fmtPct(g.revenue_yoy, 1)} / ${fmtPct(g.profit_yoy, 1)}`} sub={`Rev CAGR ${fmtPct(g.revenue_cagr, 1)}`} />
            <StatTile label="P/E / P/B" value={`${fmtNum(v.pe_trailing, 1)}x / ${fmtNum(v.pb, 2)}x`} sub={`EV/EBITDA ${fmtNum(v.ev_ebitda, 1)}x`} />
            <StatTile label="Debt / Equity" value={h.debt_to_equity != null ? `${fmtNum(h.debt_to_equity, 2)}x` : "N/A"} sub={`FCF: ${fmtCompact(h.free_cash_flow)}`} />
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Card title="Category Scores & Explanations">
              <div className="grid grid-cols-2 gap-2 text-xs mb-3">
                {Object.entries(sc.categories || {}).map(([k, val]: any) => (
                  <div key={k} className="flex justify-between rounded-lg bg-slate-50 p-2 dark:bg-slate-800/60">
                    <span className="capitalize">{k.replace(/_/g, " ")}</span>
                    <strong>{val ?? "Missing"}</strong>
                  </div>
                ))}
              </div>
              <ul className="space-y-1 text-xs text-slate-600 dark:text-slate-300">
                {(sc.explanations || []).map((ex: string, i: number) => (
                  <li key={i}>• {ex}</li>
                ))}
              </ul>
            </Card>

            <Card title="Business Profile & Governance">
              <div className="space-y-2 text-xs">
                <div><strong>Company:</strong> {bq.company_name} ({bq.sector} / {bq.industry})</div>
                <div><strong>Promoter/Insider Holding:</strong> {fmtPct(f.governance?.promoter_insider_pct, 1)} • <strong>Institutional:</strong> {fmtPct(f.governance?.institutional_pct, 1)}</div>
                <p className="line-clamp-5 text-slate-500 dark:text-slate-400">{bq.summary || "No business description available."}</p>
              </div>
            </Card>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Card title="Annual Income Statement (INR)">
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800">
                      <th className="py-1.5">Period</th>
                      <th className="py-1.5">Revenue</th>
                      <th className="py-1.5">EBITDA</th>
                      <th className="py-1.5">Net Income</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {(f.statements?.annual_income || []).map((r: any) => (
                      <tr key={r.period}>
                        <td className="py-1.5 font-mono">{r.period}</td>
                        <td className="py-1.5 tabular-nums">{fmtCompact(r.revenue)}</td>
                        <td className="py-1.5 tabular-nums">{fmtCompact(r.ebitda)}</td>
                        <td className="py-1.5 tabular-nums">{fmtCompact(r.net_income)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>

            <Card title="Balance Sheet & Cash Flows (INR)">
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800">
                      <th className="py-1.5">Period</th>
                      <th className="py-1.5">Assets</th>
                      <th className="py-1.5">Debt</th>
                      <th className="py-1.5">Operating CF</th>
                      <th className="py-1.5">Free CF</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {(f.statements?.annual_balance || []).map((r: any) => {
                      const cfRow = (f.statements?.annual_cashflow || []).find((c: any) => c.period === r.period) || {};
                      return (
                        <tr key={r.period}>
                          <td className="py-1.5 font-mono">{r.period}</td>
                          <td className="py-1.5 tabular-nums">{fmtCompact(r.total_assets)}</td>
                          <td className="py-1.5 tabular-nums">{fmtCompact(r.total_debt)}</td>
                          <td className="py-1.5 tabular-nums">{fmtCompact(cfRow.operating_cf)}</td>
                          <td className="py-1.5 tabular-nums">{fmtCompact(cfRow.free_cf)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </Card>
          </div>
        </>
      )}
    </div>
  );
};
