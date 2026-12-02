import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, fmtInr, fmtNum, fmtPct } from "../api/client";
import { Card, ErrorBox, LoadingBox, StatTile } from "../components/Ui";

export const TechnicalPage: React.FC<{ symbol: string }> = ({ symbol }) => {
  const [detail, setDetail] = useState<any>(null);
  const [history, setHistory] = useState<any[]>([]);
  const [err, setErr] = useState("");

  useEffect(() => {
    setDetail(null);
    Promise.all([api.stockDetail(symbol), api.stockHistory(symbol, 180)])
      .then(([d, h]) => {
        setDetail(d);
        setHistory(h.history || []);
      })
      .catch((e) => setErr(e.message));
  }, [symbol]);

  if (err) return <ErrorBox message={err} />;
  if (!detail) return <LoadingBox />;

  const t = detail.technical || {};

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-bold tracking-tight">Technical Analysis — {symbol}</h1>
        <p className="text-xs text-slate-500">
          Causal technical indicators computed strictly on corporate-action adjusted OHLCV ({detail.as_of_date})
        </p>
      </div>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
        <StatTile label="Technical Score" value={`${fmtNum(t.technical_score, 1)}/100`} />
        <StatTile label="RSI (14)" value={fmtNum(t.rsi_14, 1)} sub={t.rsi_14 > 70 ? "Overbought" : t.rsi_14 < 30 ? "Oversold" : "Neutral"} />
        <StatTile label="MACD Hist" value={fmtNum(t.macd_hist, 3)} tone={(t.macd_hist ?? 0) >= 0 ? "pos" : "neg"} />
        <StatTile label="ADX (14)" value={fmtNum(t.adx_14, 1)} sub={`Stoch %K: ${fmtNum(t.stoch_k_14, 1)}`} />
        <StatTile label="ATR (14)" value={fmtInr(t.atr_14)} sub={`ATR%: ${fmtPct(t.atr_pct_14)}`} />
        <StatTile label="20d Support / Res" value={`${fmtNum(t.support_20d, 0)} / ${fmtNum(t.resistance_20d, 0)}`} sub={`Rel Vol: ${fmtNum(t.relative_volume_20, 2)}x`} />
      </div>

      <Card title="Price, SMA (20 / 50 / 200) & Bollinger Bands (20, 2)">
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={history}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
              <XAxis dataKey="date" tick={{ fontSize: 10 }} minTickGap={25} />
              <YAxis domain={["auto", "auto"]} tick={{ fontSize: 10 }} width={60} />
              <Tooltip />
              <Line type="monotone" dataKey="adjusted_close" name="Adj Close" stroke="#10b981" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="sma_20" name="SMA 20" stroke="#6366f1" strokeWidth={1.3} dot={false} />
              <Line type="monotone" dataKey="sma_50" name="SMA 50" stroke="#f59e0b" strokeWidth={1.3} dot={false} />
              <Line type="monotone" dataKey="sma_200" name="SMA 200" stroke="#ec4899" strokeWidth={1.3} dot={false} />
              <Line type="monotone" dataKey="bb_upper" name="BB Upper" stroke="#94a3b8" strokeDasharray="4 4" dot={false} />
              <Line type="monotone" dataKey="bb_lower" name="BB Lower" stroke="#94a3b8" strokeDasharray="4 4" dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card title="RSI (14)">
          <div className="h-48">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                <XAxis dataKey="date" tick={{ fontSize: 10 }} minTickGap={25} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 10 }} width={35} />
                <Tooltip />
                <ReferenceLine y={70} stroke="#ef4444" strokeDasharray="3 3" />
                <ReferenceLine y={30} stroke="#10b981" strokeDasharray="3 3" />
                <Line type="monotone" dataKey="rsi_14" stroke="#8b5cf6" strokeWidth={1.8} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card title="MACD & Histogram">
          <div className="h-48">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                <XAxis dataKey="date" tick={{ fontSize: 10 }} minTickGap={25} />
                <YAxis tick={{ fontSize: 10 }} width={45} />
                <Tooltip />
                <Bar dataKey="macd_hist" name="Histogram" fill="#64748b" />
                <Line type="monotone" dataKey="macd" name="MACD" stroke="#6366f1" dot={false} strokeWidth={1.5} />
                <Line type="monotone" dataKey="macd_signal" name="Signal" stroke="#f59e0b" dot={false} strokeWidth={1.5} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card title="Volume Trend">
          <div className="h-44">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                <XAxis dataKey="date" tick={{ fontSize: 10 }} minTickGap={25} />
                <YAxis tick={{ fontSize: 10 }} width={55} />
                <Tooltip />
                <Bar dataKey="volume" fill="#0ea5e9" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card title="Detected Signals & Candlestick Patterns">
          <div className="space-y-2 text-xs">
            {(t.signals || []).map((s: any, i: number) => (
              <div key={i} className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-1.5 dark:bg-slate-800/60">
                <span className="font-medium">{s.indicator}</span>
                <span className="text-slate-500">{s.detail}</span>
                <span className="font-semibold uppercase">{s.status}</span>
              </div>
            ))}
            <div className="pt-1 text-slate-500">
              <strong>Candlestick Patterns (Latest Bar):</strong>{" "}
              {t.candlestick_patterns?.length ? t.candlestick_patterns.join(", ") : "None triggered"}
            </div>
          </div>
        </Card>
      </div>
    </div>
  );
};
