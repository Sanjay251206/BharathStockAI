import React, { useEffect, useState } from "react";
import { Download, Search } from "lucide-react";
import { api, fmtInr, fmtNum, fmtPct } from "../api/client";
import { Card, ErrorBox, LoadingBox, RecBadge, RiskBadge } from "../components/Ui";
import { PageId, StockRecord } from "../types/api";

export const ScannerPage: React.FC<{
  onSelectStock: (sym: string, page?: PageId) => void;
}> = ({ onSelectStock }) => {
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState("");
  const [category, setCategory] = useState("all");
  const [sector, setSector] = useState("all");
  const [recommendation, setRecommendation] = useState("all");
  const [riskLevel, setRiskLevel] = useState("all");
  const [search, setSearch] = useState("");
  const [sortBy, setSortBy] = useState("overall_research_score");
  const [sortDesc, setSortDesc] = useState(true);
  const [page, setPage] = useState(1);

  useEffect(() => {
    api
      .scanner({
        category,
        sector,
        recommendation,
        risk_level: riskLevel,
        search,
        sort_by: sortBy,
        sort_desc: sortDesc ? "true" : "false",
        page,
        page_size: 25,
      })
      .then(setRes)
      .catch((e) => setErr(e.message));
  }, [category, sector, recommendation, riskLevel, search, sortBy, sortDesc, page]);

  const toggleSort = (col: string) => {
    if (sortBy === col) setSortDesc(!sortDesc);
    else {
      setSortBy(col);
      setSortDesc(true);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-bold tracking-tight">AI Stock Scanner & Discovery</h1>
          <p className="text-xs text-slate-500">
            Filter eligible NSE equities across fundamental, technical, quantitative, ML, and risk criteria
          </p>
        </div>
        <a
          href={`/api/scanner/export?category=${encodeURIComponent(category)}`}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium hover:border-indigo-500 dark:border-slate-700 dark:bg-slate-900"
        >
          <Download className="h-3.5 w-3.5" />
          Export CSV
        </a>
      </div>

      <Card>
        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
          <div className="relative">
            <Search className="absolute left-2.5 top-2.5 h-3.5 w-3.5 text-slate-400" />
            <input
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setPage(1);
              }}
              placeholder="Symbol, name, industry..."
              className="w-full rounded-lg border border-slate-300 bg-white py-1.5 pl-8 pr-2.5 text-xs dark:border-slate-700 dark:bg-slate-950"
            />
          </div>

          <select
            value={category}
            onChange={(e) => {
              setCategory(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
          >
            {Object.entries(res?.categories || { all: { label: "All Eligible Stocks" } }).map(([k, v]: any) => (
              <option key={k} value={k}>
                {v.label}
              </option>
            ))}
          </select>

          <select
            value={sector}
            onChange={(e) => {
              setSector(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
          >
            <option value="all">All Sectors</option>
            {(res?.available_sectors || []).map((s: string) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>

          <select
            value={recommendation}
            onChange={(e) => {
              setRecommendation(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
          >
            <option value="all">All Labels</option>
            <option value="BUY CANDIDATE">BUY CANDIDATE</option>
            <option value="HOLD">HOLD</option>
            <option value="WATCHLIST">WATCHLIST</option>
            <option value="AVOID">AVOID</option>
            <option value="EXIT REVIEW">EXIT REVIEW</option>
          </select>

          <select
            value={riskLevel}
            onChange={(e) => {
              setRiskLevel(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
          >
            <option value="all">All Risk Levels</option>
            <option value="Low">Low Risk</option>
            <option value="Moderate">Moderate Risk</option>
            <option value="Elevated">Elevated Risk</option>
            <option value="High">High Risk</option>
          </select>
        </div>
      </Card>

      {err && <ErrorBox message={err} />}
      {!res && !err && <LoadingBox />}

      {res && (
        <Card
          title={`Matched Equities (${res.total})`}
          subtitle={`Page ${res.page} of ${res.total_pages} • Click any stock for deep research`}
        >
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] text-slate-500 dark:border-slate-800">
                  <th className="py-2 pr-3">Symbol</th>
                  <th className="py-2 pr-3">Price</th>
                  <th className="cursor-pointer py-2 pr-3" onClick={() => toggleSort("overall_research_score")}>
                    Research Score
                  </th>
                  <th className="py-2 pr-3">Label</th>
                  <th className="cursor-pointer py-2 pr-3" onClick={() => toggleSort("fundamental_score")}>
                    Fund
                  </th>
                  <th className="cursor-pointer py-2 pr-3" onClick={() => toggleSort("technical_score")}>
                    Tech
                  </th>
                  <th className="cursor-pointer py-2 pr-3" onClick={() => toggleSort("ml_prob_positive")}>
                    ML P(+)
                  </th>
                  <th className="cursor-pointer py-2 pr-3" onClick={() => toggleSort("rsi_14")}>
                    RSI(14)
                  </th>
                  <th className="cursor-pointer py-2 pr-3" onClick={() => toggleSort("relative_strength_60d")}>
                    RS(60d)
                  </th>
                  <th className="cursor-pointer py-2 pr-3" onClick={() => toggleSort("pe_trailing")}>
                    P/E
                  </th>
                  <th className="cursor-pointer py-2 pr-3" onClick={() => toggleSort("roe")}>
                    ROE
                  </th>
                  <th className="py-2">Risk</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {(res.items as StockRecord[]).map((row) => (
                  <tr
                    key={row.symbol}
                    onClick={() => onSelectStock(row.symbol, "deep")}
                    className="cursor-pointer hover:bg-slate-50 dark:hover:bg-slate-800/50"
                  >
                    <td className="py-2.5 pr-3">
                      <div className="font-mono font-semibold text-indigo-600 dark:text-indigo-400">
                        {row.symbol}
                      </div>
                      <div className="max-w-[160px] truncate text-[10px] text-slate-500">{row.company_name}</div>
                    </td>
                    <td className="py-2.5 pr-3 tabular-nums">{fmtInr(row.current_price)}</td>
                    <td className="py-2.5 pr-3 font-semibold tabular-nums">{fmtNum(row.overall_research_score, 1)}</td>
                    <td className="py-2.5 pr-3">
                      <RecBadge label={row.recommendation} />
                    </td>
                    <td className="py-2.5 pr-3 tabular-nums">{fmtNum(row.fundamental_score, 0)}</td>
                    <td className="py-2.5 pr-3 tabular-nums">{fmtNum(row.technical_score, 0)}</td>
                    <td className="py-2.5 pr-3 tabular-nums">
                      {row.ml_prob_positive != null ? `${(row.ml_prob_positive * 100).toFixed(1)}%` : "N/A"}
                    </td>
                    <td className="py-2.5 pr-3 tabular-nums">{fmtNum(row.rsi_14, 1)}</td>
                    <td
                      className={`py-2.5 pr-3 tabular-nums ${
                        (row.relative_strength_60d ?? 0) >= 0 ? "text-emerald-500" : "text-rose-500"
                      }`}
                    >
                      {fmtPct(row.relative_strength_60d)}
                    </td>
                    <td className="py-2.5 pr-3 tabular-nums">{fmtNum(row.pe_trailing, 1)}</td>
                    <td className="py-2.5 pr-3 tabular-nums">{fmtPct(row.roe, 1)}</td>
                    <td className="py-2.5">
                      <RiskBadge level={row.risk_level} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-3 flex items-center justify-between text-xs text-slate-500">
            <span>Showing {res.items.length} of {res.total}</span>
            <div className="flex gap-2">
              <button
                disabled={page <= 1}
                onClick={() => setPage((p) => p - 1)}
                className="rounded border border-slate-300 px-2.5 py-1 disabled:opacity-40 dark:border-slate-700"
              >
                Prev
              </button>
              <button
                disabled={page >= res.total_pages}
                onClick={() => setPage((p) => p + 1)}
                className="rounded border border-slate-300 px-2.5 py-1 disabled:opacity-40 dark:border-slate-700"
              >
                Next
              </button>
            </div>
          </div>
        </Card>
      )}
    </div>
  );
};
