import React, { useEffect, useState } from "react";
import { Trash2 } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, fmtInr, fmtNum, fmtPct } from "../api/client";
import { Card, ErrorBox, LoadingBox, StatTile } from "../components/Ui";

export const PortfolioPage: React.FC = () => {
  const [data, setData] = useState<any>(null);
  const [err, setErr] = useState("");
  const [form, setForm] = useState({
    symbol: "RELIANCE",
    quantity: "10",
    avg_buy_price: "1300",
    purchase_date: new Date().toISOString().slice(0, 10),
    transaction_cost: "25",
    notes: "",
  });

  const load = () => {
    api.portfolio().then(setData).catch((e) => setErr(e.message));
  };
  useEffect(load, []);

  const submitBuy = async (e: React.FormEvent) => {
    e.preventDefault();
    setErr("");
    try {
      await api.addHolding({
        symbol: form.symbol,
        quantity: Number(form.quantity),
        avg_buy_price: Number(form.avg_buy_price),
        purchase_date: form.purchase_date,
        transaction_cost: Number(form.transaction_cost || 0),
        notes: form.notes,
      });
      load();
    } catch (ex: any) {
      setErr(ex.message);
    }
  };

  const removeHolding = async (sym: string) => {
    await api.deleteHolding(sym);
    load();
  };

  if (!data && !err) return <LoadingBox />;

  const s = data?.summary || {};
  const rm = data?.risk_metrics || {};

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-bold tracking-tight">Personal Research Portfolio</h1>
        <p className="text-xs text-slate-500">
          Manual holdings tracking stored locally in SQLite • Never executes broker orders or auto-rebalances
        </p>
      </div>

      {err && <ErrorBox message={err} />}

      <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
        <StatTile label="Invested Value" value={fmtInr(s.invested_value)} />
        <StatTile label="Current Market Value" value={fmtInr(s.current_value)} />
        <StatTile
          label="Unrealized P&L"
          value={fmtInr(s.unrealized_pnl)}
          sub={fmtPct(s.unrealized_pnl_pct)}
          tone={(s.unrealized_pnl ?? 0) >= 0 ? "pos" : "neg"}
        />
        <StatTile label="Portfolio Sharpe / Beta" value={`${fmtNum(rm.sharpe_ratio, 2)} / ${fmtNum(rm.portfolio_beta, 2)}`} />
        <StatTile label="Realized P&L" value={fmtInr(s.realized_pnl)} />
      </div>

      <Card title="Add / Update Holding">
        <form onSubmit={submitBuy} className="grid grid-cols-2 gap-2.5 sm:grid-cols-6">
          <input
            value={form.symbol}
            onChange={(e) => setForm({ ...form, symbol: e.target.value.toUpperCase() })}
            placeholder="Symbol"
            required
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-slate-700 dark:bg-slate-950"
          />
          <input
            type="number"
            step="any"
            value={form.quantity}
            onChange={(e) => setForm({ ...form, quantity: e.target.value })}
            placeholder="Quantity"
            required
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
          />
          <input
            type="number"
            step="any"
            value={form.avg_buy_price}
            onChange={(e) => setForm({ ...form, avg_buy_price: e.target.value })}
            placeholder="Avg Buy Price"
            required
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
          />
          <input
            type="date"
            value={form.purchase_date}
            onChange={(e) => setForm({ ...form, purchase_date: e.target.value })}
            required
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
          />
          <input
            type="number"
            step="any"
            value={form.transaction_cost}
            onChange={(e) => setForm({ ...form, transaction_cost: e.target.value })}
            placeholder="Charges (INR)"
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
          />
          <button
            type="submit"
            className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
          >
            Save Holding
          </button>
        </form>
      </Card>

      {data?.has_holdings ? (
        <>
          <Card title="Current Holdings">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800">
                    <th className="py-2">Symbol</th>
                    <th className="py-2">Sector</th>
                    <th className="py-2">Qty</th>
                    <th className="py-2">Avg Buy</th>
                    <th className="py-2">Curr Price</th>
                    <th className="py-2">Market Value</th>
                    <th className="py-2">Weight</th>
                    <th className="py-2">Unrealized P&L</th>
                    <th className="py-2"></th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {data.holdings.map((h: any) => (
                    <tr key={h.symbol}>
                      <td className="py-2 font-mono font-semibold">{h.symbol}</td>
                      <td className="py-2 text-slate-500">{h.sector}</td>
                      <td className="py-2 tabular-nums">{h.quantity}</td>
                      <td className="py-2 tabular-nums">{fmtInr(h.avg_buy_price)}</td>
                      <td className="py-2 tabular-nums">{fmtInr(h.current_price)}</td>
                      <td className="py-2 tabular-nums">{fmtInr(h.current_value)}</td>
                      <td className="py-2 tabular-nums">{fmtPct(h.weight_pct, 1)}</td>
                      <td className={`py-2 tabular-nums font-medium ${h.unrealized_pnl >= 0 ? "text-emerald-500" : "text-rose-500"}`}>
                        {fmtInr(h.unrealized_pnl)} ({fmtPct(h.unrealized_pnl_pct)})
                      </td>
                      <td className="py-2 text-right">
                        <button onClick={() => removeHolding(h.symbol)} className="text-rose-500 hover:text-rose-400">
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Card title="Sector Allocation">
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.sector_allocation}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                    <XAxis dataKey="sector" tick={{ fontSize: 10 }} />
                    <YAxis tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} tick={{ fontSize: 10 }} />
                    <Tooltip formatter={(v: any) => fmtPct(Number(v), 1)} />
                    <Bar dataKey="weight_pct" fill="#6366f1" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card title="Holdings Pairwise Return Correlation">
              {data.correlation_matrix?.symbols?.length ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-center text-xs font-mono">
                    <thead>
                      <tr>
                        <th className="py-1"></th>
                        {data.correlation_matrix.symbols.map((sym: string) => (
                          <th key={sym} className="py-1 px-1.5 text-[10px]">{sym}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {data.correlation_matrix.symbols.map((sym: string, i: number) => (
                        <tr key={sym}>
                          <td className="py-1 pr-2 text-left text-[10px] font-semibold">{sym}</td>
                          {data.correlation_matrix.matrix[i].map((val: number, j: number) => (
                            <td
                              key={j}
                              className={`py-1 px-1.5 text-[11px] ${
                                i === j ? "bg-indigo-500/20" : val >= 0.7 ? "bg-amber-500/20" : ""
                              }`}
                            >
                              {val.toFixed(2)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="text-xs text-slate-500">Add at least 2 holdings with price history to view correlation.</div>
              )}
            </Card>
          </div>
        </>
      ) : (
        <Card title="Empty Portfolio">
          <p className="text-xs text-slate-500">No holdings entered yet. Use the form above to record research positions.</p>
        </Card>
      )}
    </div>
  );
};
