import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import { Card, ErrorBox, LoadingBox } from "../components/Ui";

export const SettingsPage: React.FC<{
  theme: "dark" | "light";
  onToggleTheme: () => void;
}> = ({ theme, onToggleTheme }) => {
  const [settings, setSettings] = useState<any>(null);
  const [weights, setWeights] = useState<any>(null);
  const [msg, setMsg] = useState("");
  const [err, setErr] = useState("");

  useEffect(() => {
    api
      .settings()
      .then((s) => {
        setSettings(s);
        setWeights(s.recommendation_weights);
      })
      .catch((e) => setErr(e.message));
  }, []);

  const saveWeights = async (e: React.FormEvent) => {
    e.preventDefault();
    setMsg("");
    try {
      const res = await api.updateWeights(weights);
      setWeights(res.recommendation_weights);
      setMsg("Research score weights updated and cache cleared.");
    } catch (ex: any) {
      setErr(ex.message);
    }
  };

  if (err) return <ErrorBox message={err} />;
  if (!settings || !weights) return <LoadingBox />;

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-bold tracking-tight">Platform Settings & Operations</h1>
        <p className="text-xs text-slate-500">
          Configure research scoring weights, trigger data refresh / ML training, and manage theme
        </p>
      </div>

      {msg && <div className="rounded-lg bg-emerald-500/15 p-3 text-xs text-emerald-500">{msg}</div>}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card title="Multi-Factor Recommendation Weights" subtitle="Normalized automatically upon save">
          <form onSubmit={saveWeights} className="space-y-2.5 text-xs">
            {Object.entries(weights).map(([k, val]: any) => (
              <div key={k} className="flex items-center justify-between gap-4">
                <label className="w-36 capitalize">{k.replace(/_/g, " ")}</label>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={val}
                  onChange={(e) => setWeights({ ...weights, [k]: Number(e.target.value) })}
                  className="flex-1"
                />
                <span className="w-12 text-right font-mono">{(Number(val) * 100).toFixed(0)}%</span>
              </div>
            ))}
            <button
              type="submit"
              className="mt-2 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
            >
              Apply Weights
            </button>
          </form>
        </Card>

        <Card title="Appearance & Operations">
          <div className="space-y-3 text-xs">
            <div className="flex items-center justify-between">
              <span>Dashboard Theme</span>
              <button
                onClick={onToggleTheme}
                className="rounded-lg border border-slate-300 px-3 py-1.5 font-medium dark:border-slate-700"
              >
                Current: {theme.toUpperCase()} (Switch)
              </button>
            </div>
            <div className="flex items-center justify-between">
              <span>Incremental Market Refresh</span>
              <button
                onClick={async () => {
                  const r = await api.refreshData({ fetch_fundamentals: true, fetch_news: true });
                  setMsg(r.message || r.status);
                }}
                className="rounded-lg bg-slate-800 px-3 py-1.5 text-white hover:bg-slate-700"
              >
                Trigger Refresh
              </button>
            </div>
            <div className="flex items-center justify-between">
              <span>Walk-Forward ML Retraining</span>
              <button
                onClick={async () => {
                  const r = await api.trainModels();
                  setMsg(r.message || r.status);
                }}
                className="rounded-lg bg-indigo-600 px-3 py-1.5 text-white hover:bg-indigo-500"
              >
                Trigger ML Training
              </button>
            </div>
          </div>
        </Card>
      </div>

      <Card title="Configured Benchmarks, Horizons & Indian Delivery Cost Assumptions">
        <div className="grid grid-cols-1 gap-4 text-xs md:grid-cols-2">
          <div>
            <div className="mb-1 font-semibold">ML Horizons (Trading Sessions)</div>
            <div className="font-mono">{(settings.ml?.horizons || []).join(", ")}</div>
            <div className="mt-2 mb-1 font-semibold">Benchmarks</div>
            {(settings.universe?.benchmark_indices || []).map((b: any) => (
              <div key={b.symbol} className="font-mono">{b.symbol} — {b.name}</div>
            ))}
          </div>
          <div>
            <div className="mb-1 font-semibold">Backtest Cost Assumptions</div>
            <pre className="rounded bg-slate-100 p-2 font-mono text-[11px] dark:bg-slate-950">
              {JSON.stringify(settings.backtest_costs, null, 2)}
            </pre>
          </div>
        </div>
      </Card>
    </div>
  );
};
