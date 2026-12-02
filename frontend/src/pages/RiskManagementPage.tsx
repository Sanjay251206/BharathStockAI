import React, { useEffect, useState } from "react";
import { api, fmtInr, fmtNum, fmtPct } from "../api/client";
import { Card, ErrorBox, LoadingBox, RiskBadge, StatTile } from "../components/Ui";

export const RiskManagementPage: React.FC = () => {
  const [data, setData] = useState<any>(null);
  const [err, setErr] = useState("");

  useEffect(() => {
    api.risk().then(setData).catch((e) => setErr(e.message));
  }, []);

  if (err) return <ErrorBox message={err} />;
  if (!data) return <LoadingBox />;

  const risk = data.risk || {};
  const rm = risk.summary || {};

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold tracking-tight">Portfolio Risk Management</h1>
          <p className="text-xs text-slate-500">
            Volatility, VaR/CVaR, concentration checks, correlation risk, and stress scenarios
          </p>
        </div>
        <RiskBadge level={risk.overall_risk_level || "N/A"} />
      </div>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
        <StatTile label="Ann. Volatility" value={fmtPct(rm.annualized_volatility)} />
        <StatTile label="Max Drawdown" value={fmtPct(rm.max_drawdown)} tone="neg" />
        <StatTile label="Portfolio Beta" value={fmtNum(rm.portfolio_beta, 2)} />
        <StatTile label="Sharpe / Sortino" value={`${fmtNum(rm.sharpe_ratio, 2)} / ${fmtNum(rm.sortino_ratio, 2)}`} />
        <StatTile label="Daily VaR (95%)" value={fmtPct(rm.var_95_daily)} sub={fmtInr(rm.var_95_inr)} />
        <StatTile label="Daily CVaR (95%)" value={fmtPct(rm.cvar_95_daily)} sub={fmtInr(rm.cvar_95_inr)} />
      </div>

      <Card title={`Active Risk Alerts (${risk.alerts?.length || 0})`}>
        {risk.alerts?.length ? (
          <div className="space-y-2 text-xs">
            {risk.alerts.map((a: any, i: number) => (
              <div
                key={i}
                className={`rounded-lg border p-2.5 ${
                  a.severity === "high"
                    ? "border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300"
                    : "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300"
                }`}
              >
                <span className="font-semibold uppercase">[{a.severity}] {a.category} ({a.symbol}):</span> {a.message}
              </div>
            ))}
          </div>
        ) : (
          <div className="text-xs text-slate-500">{risk.note || "No concentration or tail-risk alerts detected."}</div>
        )}
      </Card>

      <Card title="Scenario Stress Tests" subtitle={risk.note}>
        {risk.scenarios?.length ? (
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
            {risk.scenarios.map((s: any) => (
              <div key={s.name} className="rounded-lg border border-slate-200 p-3 text-xs dark:border-slate-800">
                <div className="font-semibold">{s.name}</div>
                <div className="mt-1 text-lg font-bold tabular-nums">{fmtPct(s.estimated_impact_pct)} ({fmtInr(s.estimated_impact_inr)})</div>
                <div className="mt-1 text-[11px] text-slate-500">{s.assumption}</div>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-xs text-slate-500">Add holdings to compute portfolio stress scenarios.</div>
        )}
      </Card>
    </div>
  );
};
