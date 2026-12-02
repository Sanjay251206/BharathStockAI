import React, { useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, fmtCompact, fmtInr, fmtNum, fmtPct } from "../api/client";
import { Card, ErrorBox, LoadingBox, RecBadge, RiskBadge, StatTile } from "../components/Ui";

export const StockDeepAnalysisPage: React.FC<{ symbol: string }> = ({ symbol }) => {
  const [detail, setDetail] = useState<any>(null);
  const [history, setHistory] = useState<any[]>([]);
  const [err, setErr] = useState("");
  const [activeHorizon, setActiveHorizon] = useState("20");

  useEffect(() => {
    setDetail(null);
    setErr("");
    Promise.all([api.stockDetail(symbol, false), api.stockHistory(symbol, 252)])
      .then(([d, h]) => {
        setDetail(d);
        setHistory(h.history || []);
        const keys = Object.keys(d.predictions || {});
        if (keys.length && !keys.includes("20")) setActiveHorizon(keys[0]);
      })
      .catch((e) => setErr(e.message));
  }, [symbol]);

  if (err) return <ErrorBox message={err} />;
  if (!detail) return <LoadingBox text={`Loading deep research for ${symbol}...`} />;

  const rec = detail.recommendation || {};
  const tech = detail.technical || {};
  const quant = detail.quantitative || {};
  const fund = detail.fundamental || {};
  const sent = detail.sentiment || {};
  const preds = detail.predictions || {};
  const selPred = preds[activeHorizon] || Object.values(preds)[0];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-xl font-bold tracking-tight">
              {rec.company_name} <span className="font-mono text-indigo-500">({detail.symbol})</span>
            </h1>
            <RecBadge label={rec.recommendation} />
            <RiskBadge level={rec.risk_level} />
          </div>
          <p className="mt-0.5 text-xs text-slate-500">
            {fund.business_quality?.sector || "Sector N/A"} • {fund.business_quality?.industry || "Industry N/A"} •
            Market Cap: {fmtCompact(fund.business_quality?.market_cap)} • Data Date: {detail.as_of_date}
          </p>
        </div>
        <div className="text-right">
          <div className="text-2xl font-bold tabular-nums">{fmtInr(rec.current_price)}</div>
          <div className="text-[11px] text-slate-500">
            Adj Close: {fmtInr(rec.adjusted_close)} • Score: {fmtNum(rec.overall_research_score, 1)}/100
          </div>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
        <StatTile label="Overall Score" value={`${fmtNum(rec.overall_research_score, 1)}/100`} sub={`Coverage ${rec.evidence_coverage_pct}%`} />
        <StatTile label="Fundamental" value={rec.scores?.fundamental_score ?? "N/A"} sub={rec.valuation_status} />
        <StatTile label="Technical" value={rec.scores?.technical_score ?? "N/A"} sub={`RSI: ${fmtNum(tech.rsi_14, 1)}`} />
        <StatTile label="Quantitative" value={rec.scores?.quantitative_score ?? "N/A"} sub={`Sharpe: ${fmtNum(quant.sharpe_ratio, 2)}`} />
        <StatTile
          label="ML Evidence"
          value={rec.scores?.ml_score ?? "N/A"}
          sub={selPred?.available ? `P(+): ${(selPred.prob_positive_return * 100).toFixed(1)}%` : "Not trained"}
        />
        <StatTile label="Sentiment" value={rec.scores?.sentiment_score ?? "N/A"} sub={`${sent.article_count ?? 0} articles`} />
      </div>

      <Card title="Adjusted Price & Moving Averages (Last 252 Sessions)" subtitle="SMA 20 & SMA 50 overlaid on adjusted close">
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={history}>
              <defs>
                <linearGradient id="pxGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#10b981" stopOpacity={0.25} />
                  <stop offset="95%" stopColor="#10b981" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
              <XAxis dataKey="date" tick={{ fontSize: 10 }} minTickGap={30} />
              <YAxis domain={["auto", "auto"]} tick={{ fontSize: 10 }} width={60} />
              <Tooltip />
              <Area type="monotone" dataKey="adjusted_close" name="Adj Close" stroke="#10b981" strokeWidth={2} fill="url(#pxGrad)" />
              <Line type="monotone" dataKey="sma_20" name="SMA 20" stroke="#6366f1" dot={false} strokeWidth={1.5} />
              <Line type="monotone" dataKey="sma_50" name="SMA 50" stroke="#f59e0b" dot={false} strokeWidth={1.5} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card
          title="Machine Learning Multi-Horizon Forecast & SHAP Drivers"
          subtitle="Statistical model outputs with calibrated uncertainty — never guaranteed returns"
          action={
            <div className="flex gap-1">
              {Object.keys(preds).map((h) => (
                <button
                  key={h}
                  onClick={() => setActiveHorizon(h)}
                  className={`rounded px-2 py-0.5 text-xs font-medium ${
                    activeHorizon === h ? "bg-indigo-600 text-white" : "bg-slate-100 dark:bg-slate-800"
                  }`}
                >
                  {h}d
                </button>
              ))}
            </div>
          }
        >
          {selPred?.available ? (
            <div className="space-y-3 text-xs">
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                <div className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-800/60">
                  <div className="text-slate-500">Prob(+) Return</div>
                  <div className="text-base font-bold tabular-nums">{(selPred.prob_positive_return * 100).toFixed(1)}%</div>
                </div>
                <div className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-800/60">
                  <div className="text-slate-500">Expected Return</div>
                  <div className="text-base font-bold tabular-nums">{fmtPct(selPred.expected_return)}</div>
                </div>
                <div className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-800/60">
                  <div className="text-slate-500">Beat NIFTY 50 Prob</div>
                  <div className="text-base font-bold tabular-nums">
                    {selPred.prob_outperform_nifty50 != null ? `${(selPred.prob_outperform_nifty50 * 100).toFixed(1)}%` : "N/A"}
                  </div>
                </div>
              </div>
              <div className="rounded-lg border border-slate-200 p-2.5 dark:border-slate-800">
                <div>
                  <strong>80% Return Interval:</strong> [{fmtPct(selPred.prediction_interval_80?.[0])}, {fmtPct(selPred.prediction_interval_80?.[1])}] •{" "}
                  <strong>Pred Vol:</strong> {fmtPct(selPred.predicted_volatility)} •{" "}
                  <strong>Model:</strong> <span className="font-mono">{selPred.model_family}</span> (Holdout Acc: {selPred.holdout_accuracy != null ? `${(selPred.holdout_accuracy * 100).toFixed(1)}%` : "N/A"})
                </div>
              </div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <div>
                  <div className="mb-1 font-semibold text-emerald-500">Top Positive Factors (SHAP)</div>
                  {(selPred.top_positive_factors || []).map((f: any) => (
                    <div key={f.feature} className="flex justify-between py-0.5 font-mono text-[11px]">
                      <span>{f.feature}</span>
                      <span className="text-emerald-500">+{f.contribution.toFixed(4)}</span>
                    </div>
                  ))}
                </div>
                <div>
                  <div className="mb-1 font-semibold text-rose-500">Top Negative Factors (SHAP)</div>
                  {(selPred.top_negative_factors || []).map((f: any) => (
                    <div key={f.feature} className="flex justify-between py-0.5 font-mono text-[11px]">
                      <span>{f.feature}</span>
                      <span className="text-rose-500">{f.contribution.toFixed(4)}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div className="py-8 text-center text-xs text-slate-500">No trained ML model active yet. Train models from Model Performance or Settings.</div>
          )}
        </Card>

        <Card title="AI Research Evidence & Statistical Scenarios">
          <div className="space-y-3 text-xs">
            <div className="space-y-1">
              <div className="font-semibold text-slate-700 dark:text-slate-200">Classification Rationale</div>
              {(rec.reasons || []).map((r: string, i: number) => (
                <div key={i} className="text-slate-600 dark:text-slate-300">• {r}</div>
              ))}
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <div className="rounded-lg bg-emerald-500/10 p-2.5">
                <div className="mb-1 font-semibold text-emerald-600 dark:text-emerald-400">Positive Drivers</div>
                {(rec.key_positive_factors || []).map((f: string, i: number) => (
                  <div key={i}>+ {f}</div>
                ))}
              </div>
              <div className="rounded-lg bg-rose-500/10 p-2.5">
                <div className="mb-1 font-semibold text-rose-600 dark:text-rose-400">Negative Drivers & Risks</div>
                {(rec.key_negative_factors || []).map((f: string, i: number) => (
                  <div key={i}>- {f}</div>
                ))}
              </div>
            </div>
            <div className="rounded-lg border border-slate-200 p-2.5 dark:border-slate-800 space-y-1">
              <div className="font-semibold">Statistical Scenarios (Not Price Targets)</div>
              <div><strong>Bull:</strong> {rec.scenarios?.bull_case}</div>
              <div><strong>Base:</strong> {rec.scenarios?.base_case}</div>
              <div><strong>Bear:</strong> {rec.scenarios?.bear_case}</div>
            </div>
            <div className="text-[11px] text-slate-500">
              <strong>Data Limitations:</strong> {(rec.data_limitations || []).join(" ")}
            </div>
          </div>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card title="Quantitative Risk & Benchmark Profile">
          <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
            <div>CAGR: <strong>{fmtPct(quant.cagr)}</strong></div>
            <div>Ann. Vol: <strong>{fmtPct(quant.ann_volatility)}</strong></div>
            <div>Sharpe: <strong>{fmtNum(quant.sharpe_ratio, 2)}</strong></div>
            <div>Sortino: <strong>{fmtNum(quant.sortino_ratio, 2)}</strong></div>
            <div>Max Drawdown: <strong>{fmtPct(quant.max_drawdown)}</strong></div>
            <div>Beta (60d): <strong>{fmtNum(quant.beta_60d, 2)}</strong></div>
            <div>95% Daily VaR: <strong>{fmtPct(quant.var_95_daily)}</strong></div>
            <div>95% Daily CVaR: <strong>{fmtPct(quant.cvar_95_daily)}</strong></div>
            <div>60d RS vs NIFTY: <strong>{fmtPct(quant.relative_strength_60d)}</strong></div>
          </div>
        </Card>

        <Card
          title="Industry Peer Comparison"
          subtitle={fund.peer_comparison?.note || "Same sector/industry peers"}
        >
          {fund.peer_comparison?.peers?.length ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-[11px] text-slate-500 dark:border-slate-800">
                    <th className="py-1.5">Symbol</th>
                    <th className="py-1.5">P/E</th>
                    <th className="py-1.5">P/B</th>
                    <th className="py-1.5">ROE</th>
                    <th className="py-1.5">Fund Score</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {fund.peer_comparison.peers.map((p: any) => (
                    <tr key={p.symbol}>
                      <td className="py-1.5 font-mono font-semibold">{p.symbol}</td>
                      <td className="py-1.5 tabular-nums">{fmtNum(p.pe_trailing, 1)}</td>
                      <td className="py-1.5 tabular-nums">{fmtNum(p.pb, 2)}</td>
                      <td className="py-1.5 tabular-nums">{fmtPct(p.roe, 1)}</td>
                      <td className="py-1.5 tabular-nums">{fmtNum(p.fundamental_score, 1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="text-xs text-slate-500">{fund.peer_comparison?.note || "No cached peers."}</div>
          )}
        </Card>
      </div>
    </div>
  );
};
