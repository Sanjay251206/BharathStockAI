import React, { useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, fmtInr, fmtNum, fmtPct } from "../api/client";
import { Card, ErrorBox, LoadingBox, StatTile } from "../components/Ui";

export const BacktestingPage: React.FC = () => {
  const [strategy, setStrategy] = useState("sma_crossover");
  const [maxPos, setMaxPos] = useState(5);
  const [rebal, setRebal] = useState(5);
  const [stopLoss, setStopLoss] = useState(0.12);
  const [res, setRes] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState("");

  const runBt = async () => {
    setLoading(true);
    setErr("");
    try {
      const out = await api.runBacktest({
        strategy,
        max_positions: maxPos,
        rebalance_every_n_sessions: rebal,
        stop_loss_pct: stopLoss || null,
      });
      setRes(out);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runBt();
  }, []);

  const m = res?.metrics || {};
  const bh = res?.benchmarks?.buy_and_hold || {};

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-bold tracking-tight">Historical Backtesting & Strategy Evaluation</h1>
          <p className="text-xs text-slate-500">
            t → t+1 execution lag • Full Indian delivery costs (STT, stamp duty, GST, brokerage, slippage)
          </p>
        </div>
      </div>

      <Card>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
          <div>
            <label className="text-[11px] text-slate-500">Strategy</label>
            <select
              value={strategy}
              onChange={(e) => setStrategy(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
            >
              <option value="sma_crossover">SMA(20/50) Trend Crossover</option>
              <option value="relative_strength">Relative Strength vs NIFTY 50</option>
              <option value="rsi_momentum">RSI Momentum (50-74)</option>
              <option value="buy_and_hold">Equal-Weight Buy & Hold</option>
            </select>
          </div>
          <div>
            <label className="text-[11px] text-slate-500">Max Positions</label>
            <input
              type="number"
              min={1}
              max={20}
              value={maxPos}
              onChange={(e) => setMaxPos(Number(e.target.value))}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
            />
          </div>
          <div>
            <label className="text-[11px] text-slate-500">Rebalance (Sessions)</label>
            <input
              type="number"
              min={1}
              max={60}
              value={rebal}
              onChange={(e) => setRebal(Number(e.target.value))}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
            />
          </div>
          <div>
            <label className="text-[11px] text-slate-500">Stop Loss (Fraction)</label>
            <input
              type="number"
              step="0.01"
              value={stopLoss}
              onChange={(e) => setStopLoss(Number(e.target.value))}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
            />
          </div>
          <div className="flex items-end">
            <button
              onClick={runBt}
              disabled={loading}
              className="w-full rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              {loading ? "Simulating..." : "Run Backtest"}
            </button>
          </div>
        </div>
      </Card>

      {err && <ErrorBox message={err} />}
      {!res && !err && <LoadingBox text="Running historical simulation..." />}

      {res && (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
            <StatTile label="Total Return" value={fmtPct(m.total_return)} sub={`Buy&Hold: ${fmtPct(bh.total_return)}`} tone={(m.total_return ?? 0) >= 0 ? "pos" : "neg"} />
            <StatTile label="CAGR" value={fmtPct(m.cagr)} sub={`NIFTY50: ${fmtPct(m.benchmark_total_return)}`} />
            <StatTile label="Sharpe / Sortino" value={`${fmtNum(m.sharpe_ratio, 2)} / ${fmtNum(m.sortino_ratio, 2)}`} />
            <StatTile label="Max Drawdown" value={fmtPct(m.max_drawdown)} tone="neg" />
            <StatTile label="Win Rate / PF" value={`${fmtPct(m.win_rate, 1)} / ${fmtNum(m.profit_factor, 2)}`} sub={`${m.total_trades} closed trades`} />
            <StatTile label="Tx Costs Paid" value={fmtInr(m.total_transaction_costs_inr)} sub={`Turnover ${fmtNum(m.turnover_ratio, 2)}x`} />
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Card title="Equity Curve vs NIFTY 50 & Buy-and-Hold">
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={res.equity_curve}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                    <XAxis dataKey="date" tick={{ fontSize: 10 }} minTickGap={30} />
                    <YAxis domain={["auto", "auto"]} tick={{ fontSize: 10 }} width={65} />
                    <Tooltip />
                    <Line type="monotone" dataKey="equity" name="Strategy" stroke="#6366f1" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="buy_and_hold_equity" name="Buy & Hold" stroke="#10b981" strokeWidth={1.5} dot={false} />
                    <Line type="monotone" dataKey="benchmark_equity" name="NIFTY 50" stroke="#f59e0b" strokeWidth={1.5} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card title="Strategy Drawdown Curve">
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={res.equity_curve}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                    <XAxis dataKey="date" tick={{ fontSize: 10 }} minTickGap={30} />
                    <YAxis tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} tick={{ fontSize: 10 }} width={45} />
                    <Tooltip formatter={(v: any) => fmtPct(Number(v))} />
                    <Area type="monotone" dataKey="drawdown" stroke="#ef4444" fill="#ef4444" fillOpacity={0.25} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>

          <Card title="Bias Controls & Strategy Limitations">
            <ul className="space-y-1 text-xs text-slate-600 dark:text-slate-300">
              {(res.limitations || []).map((l: string, i: number) => (
                <li key={i}>• {l}</li>
              ))}
            </ul>
          </Card>
        </>
      )}
    </div>
  );
};
