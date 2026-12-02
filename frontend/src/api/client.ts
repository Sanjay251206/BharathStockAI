const API_BASE = "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<any>("/health"),
  marketOverview: () => request<any>("/market/overview"),
  scanner: (params: Record<string, string | number | undefined>) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "" && v !== "all") qs.set(k, String(v));
    });
    return request<any>(`/scanner?${qs.toString()}`);
  },
  stockDetail: (symbol: string, fetchLive = false) =>
    request<any>(`/stocks/${encodeURIComponent(symbol)}?fetch_live=${fetchLive}`),
  stockHistory: (symbol: string, limit = 252) =>
    request<any>(`/stocks/${encodeURIComponent(symbol)}/history?limit=${limit}`),
  recommendations: (label?: string) =>
    request<any>(`/recommendations${label && label !== "all" ? `?label=${encodeURIComponent(label)}` : ""}`),
  news: (symbol?: string, eventType?: string) => {
    const qs = new URLSearchParams();
    if (symbol) qs.set("symbol", symbol);
    if (eventType && eventType !== "all") qs.set("event_type", eventType);
    return request<any>(`/news?${qs.toString()}`);
  },
  portfolio: () => request<any>("/portfolio"),
  addHolding: (body: any) =>
    request<any>("/portfolio/holdings", { method: "POST", body: JSON.stringify(body) }),
  sellHolding: (body: any) =>
    request<any>("/portfolio/sell", { method: "POST", body: JSON.stringify(body) }),
  deleteHolding: (symbol: string) =>
    request<any>(`/portfolio/holdings/${encodeURIComponent(symbol)}`, { method: "DELETE" }),
  risk: () => request<any>("/risk"),
  runBacktest: (body: any) =>
    request<any>("/backtest", { method: "POST", body: JSON.stringify(body) }),
  backtestHistory: () => request<any>("/backtest/history"),
  modelPerformance: () => request<any>("/models/performance"),
  trainModels: () => request<any>("/models/train", { method: "POST" }),
  dataQuality: () => request<any>("/data-quality"),
  refreshData: (body: any) =>
    request<any>("/data/refresh", { method: "POST", body: JSON.stringify(body) }),
  settings: () => request<any>("/settings"),
  updateWeights: (body: any) =>
    request<any>("/settings/weights", { method: "PUT", body: JSON.stringify(body) }),
  askAssistant: (query: string) =>
    request<any>("/assistant/query", { method: "POST", body: JSON.stringify({ query }) }),
};

export const fmtPct = (v: number | null | undefined, digits = 2) =>
  v === null || v === undefined ? "N/A" : `${v >= 0 ? "+" : ""}${(v * 100).toFixed(digits)}%`;

export const fmtNum = (v: number | null | undefined, digits = 2) =>
  v === null || v === undefined ? "N/A" : v.toLocaleString("en-IN", { maximumFractionDigits: digits });

export const fmtInr = (v: number | null | undefined) =>
  v === null || v === undefined
    ? "N/A"
    : `₹${v.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

export const fmtCompact = (v: number | null | undefined) => {
  if (v === null || v === undefined) return "N/A";
  const abs = Math.abs(v);
  if (abs >= 1e12) return `₹${(v / 1e12).toFixed(2)}T`;
  if (abs >= 1e7) return `₹${(v / 1e7).toFixed(2)}Cr`;
  if (abs >= 1e5) return `₹${(v / 1e5).toFixed(2)}L`;
  return `₹${v.toLocaleString("en-IN", { maximumFractionDigits: 0 })}`;
};
