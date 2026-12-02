import React, { useEffect, useState } from "react";
import { api, fmtInr, fmtNum, fmtPct } from "../api/client";
import { Card, ErrorBox, LoadingBox, RecBadge, RiskBadge } from "../components/Ui";
import { PageId } from "../types/api";

export const RecommendationsPage: React.FC<{
  onSelectStock: (sym: string, page?: PageId) => void;
}> = ({ onSelectStock }) => {
  const [data, setData] = useState<any>(null);
  const [label, setLabel] = useState("all");
  const [err, setErr] = useState("");

  useEffect(() => {
    api.recommendations(label).then(setData).catch((e) => setErr(e.message));
  }, [label]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-bold tracking-tight">Explainable AI Recommendations</h1>
          <p className="text-xs text-slate-500">
            Research classifications combining fundamentals, technicals, quantitative risk, ML, and sentiment
          </p>
        </div>
        <select
          value={label}
          onChange={(e) => setLabel(e.target.value)}
          className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-900"
        >
          <option value="all">All Classifications</option>
          <option value="BUY CANDIDATE">BUY CANDIDATE</option>
          <option value="HOLD">HOLD</option>
          <option value="WATCHLIST">WATCHLIST</option>
          <option value="AVOID">AVOID</option>
          <option value="EXIT REVIEW">EXIT REVIEW</option>
        </select>
      </div>

      {err && <ErrorBox message={err} />}
      {!data && !err && <LoadingBox />}

      {data && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {(data.items || []).map((r: any) => (
            <Card
              key={r.symbol}
              title={`${r.company_name} (${r.symbol})`}
              subtitle={`As of ${r.as_of_date} • Price ${fmtInr(r.current_price)} • Valuation: ${r.valuation_status}`}
              action={
                <div className="flex items-center gap-2">
                  <RecBadge label={r.recommendation} />
                  <RiskBadge level={r.risk_level} />
                </div>
              }
            >
              <div className="space-y-2.5 text-xs">
                <div className="grid grid-cols-3 gap-2 rounded-lg bg-slate-50 p-2 dark:bg-slate-800/60 sm:grid-cols-6">
                  <div>Overall: <strong>{fmtNum(r.overall_research_score, 1)}</strong></div>
                  <div>Fund: <strong>{fmtNum(r.scores?.fundamental_score, 0)}</strong></div>
                  <div>Tech: <strong>{fmtNum(r.scores?.technical_score, 0)}</strong></div>
                  <div>Quant: <strong>{fmtNum(r.scores?.quantitative_score, 0)}</strong></div>
                  <div>ML: <strong>{fmtNum(r.scores?.ml_score, 0)}</strong></div>
                  <div>Sent: <strong>{fmtNum(r.scores?.sentiment_score, 0)}</strong></div>
                </div>
                <div>
                  <strong>Reasons:</strong> {(r.reasons || []).join(" ")}
                </div>
                {r.expected_return_estimate != null && (
                  <div>
                    <strong>ML Est. Return:</strong> {fmtPct(r.expected_return_estimate)}{" "}
                    (80% CI: [{fmtPct(r.uncertainty_interval_80?.[0])}, {fmtPct(r.uncertainty_interval_80?.[1])}])
                  </div>
                )}
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  <div className="text-emerald-600 dark:text-emerald-400">
                    {(r.key_positive_factors || []).slice(0, 3).map((p: string, i: number) => (
                      <div key={i}>+ {p}</div>
                    ))}
                  </div>
                  <div className="text-rose-600 dark:text-rose-400">
                    {(r.key_negative_factors || []).slice(0, 3).map((n: string, i: number) => (
                      <div key={i}>- {n}</div>
                    ))}
                  </div>
                </div>
                <div className="flex items-center justify-between pt-1">
                  <span className="text-[11px] text-slate-400">
                    Coverage {r.evidence_coverage_pct}% • {(r.data_limitations || [])[0]}
                  </span>
                  <button
                    onClick={() => onSelectStock(r.symbol, "deep")}
                    className="font-medium text-indigo-500 hover:underline"
                  >
                    Deep Analysis →
                  </button>
                </div>
              </div>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
};
