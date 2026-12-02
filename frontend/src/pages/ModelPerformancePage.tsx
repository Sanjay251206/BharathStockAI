import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, fmtNum, fmtPct } from "../api/client";
import { Card, ErrorBox, LoadingBox, StatTile } from "../components/Ui";

export const ModelPerformancePage: React.FC = () => {
  const [data, setData] = useState<any>(null);
  const [err, setErr] = useState("");
  const [trainingMsg, setTrainingMsg] = useState("");

  const load = () => {
    api.modelPerformance().then(setData).catch((e) => setErr(e.message));
  };
  useEffect(load, []);

  const triggerTrain = async () => {
    const res = await api.trainModels();
    setTrainingMsg(res.message || res.status);
  };

  if (err) return <ErrorBox message={err} />;
  if (!data) return <LoadingBox />;

  const activeModels = (data.models || []).filter((m: any) => m.is_active === 1);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-bold tracking-tight">ML Model Performance & Drift Monitoring</h1>
          <p className="text-xs text-slate-500">
            Strictly chronological walk-forward validation + untouched holdout evaluation with embargo & PSI drift checks
          </p>
        </div>
        <div className="flex items-center gap-2">
          {trainingMsg && <span className="text-xs text-indigo-500">{trainingMsg}</span>}
          <button
            onClick={triggerTrain}
            className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
          >
            Retrain All Horizons
          </button>
        </div>
      </div>

      {activeModels.length === 0 ? (
        <Card title="No Active Trained Models">
          <p className="text-xs text-slate-500">Run the training pipeline or click Retrain All Horizons once historical features are built.</p>
        </Card>
      ) : (
        <>
          <Card title="Active Horizon Models (Holdout Test Evaluation)">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800">
                    <th className="py-2">Horizon</th>
                    <th className="py-2">Family</th>
                    <th className="py-2">Holdout Acc</th>
                    <th className="py-2">Baseline</th>
                    <th className="py-2">Balanced Acc</th>
                    <th className="py-2">ROC-AUC</th>
                    <th className="py-2">F1</th>
                    <th className="py-2">High-Conf Acc (Cov)</th>
                    <th className="py-2">Brier</th>
                    <th className="py-2">Reg MAE</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {activeModels.map((m: any) => {
                    const hm = m.metrics?.holdout_positive_metrics || {};
                    const rm = m.metrics?.holdout_regression_metrics || {};
                    return (
                      <tr key={m.model_id}>
                        <td className="py-2 font-mono font-semibold">{m.horizon} sessions</td>
                        <td className="py-2 font-mono">{m.model_family}</td>
                        <td className="py-2 font-semibold tabular-nums">{fmtPct(hm.accuracy, 1)}</td>
                        <td className="py-2 tabular-nums text-slate-500">{fmtPct(hm.majority_baseline_accuracy, 1)}</td>
                        <td className="py-2 tabular-nums">{fmtPct(hm.balanced_accuracy, 1)}</td>
                        <td className="py-2 font-semibold tabular-nums">{fmtNum(hm.roc_auc, 3)}</td>
                        <td className="py-2 tabular-nums">{fmtNum(hm.f1, 3)}</td>
                        <td className="py-2 tabular-nums">
                          {hm.high_confidence_accuracy != null
                            ? `${(hm.high_confidence_accuracy * 100).toFixed(1)}% (${(hm.high_confidence_coverage * 100).toFixed(0)}%)`
                            : "N/A"}
                        </td>
                        <td className="py-2 tabular-nums">{fmtNum(hm.brier_score, 4)}</td>
                        <td className="py-2 tabular-nums">{fmtPct(rm.mae, 2)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Card>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {activeModels[0]?.metrics?.holdout_positive_metrics?.calibration_bins?.length > 0 && (
              <Card title={`Probability Calibration Curve (${activeModels[0].horizon}d Holdout)`}>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={activeModels[0].metrics.holdout_positive_metrics.calibration_bins}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                      <XAxis dataKey="bin" tick={{ fontSize: 10 }} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Line type="monotone" dataKey="mean_pred_prob" name="Predicted Prob" stroke="#6366f1" strokeWidth={2} />
                      <Line type="monotone" dataKey="empirical_freq" name="Observed Freq" stroke="#10b981" strokeWidth={2} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </Card>
            )}

            <Card title={`Top Feature Importances (${activeModels[0].horizon}d)`}>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={(activeModels[0]?.metrics?.top_features || []).slice(0, 10)} layout="vertical" margin={{ left: 30 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                    <XAxis type="number" tick={{ fontSize: 10 }} />
                    <YAxis type="category" dataKey="feature" width={135} tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Bar dataKey="importance" fill="#6366f1" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>

          <Card title="Feature Drift Monitoring (Population Stability Index — Latest 20 Sessions vs Training)">
            {data.drift?.length ? (
              <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
                {data.drift.map((d: any) => (
                  <div key={d.feature} className="rounded-lg border border-slate-200 p-2.5 dark:border-slate-800">
                    <div className="font-mono text-[11px]">{d.feature}</div>
                    <div className="mt-1 flex items-center justify-between">
                      <strong>PSI: {d.psi.toFixed(3)}</strong>
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] ${
                          d.status === "stable"
                            ? "bg-emerald-500/15 text-emerald-500"
                            : d.status === "moderate_drift"
                            ? "bg-amber-500/15 text-amber-500"
                            : "bg-rose-500/15 text-rose-500"
                        }`}
                      >
                        {d.status}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="text-xs text-slate-500">Feature drift stats unavailable.</div>
            )}
          </Card>
        </>
      )}
    </div>
  );
};
