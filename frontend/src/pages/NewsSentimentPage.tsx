import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import { Card, ErrorBox, LoadingBox, StatTile } from "../components/Ui";

export const NewsSentimentPage: React.FC<{ symbol: string }> = ({ symbol }) => {
  const [filterSym, setFilterSym] = useState("");
  const [eventType, setEventType] = useState("all");
  const [data, setData] = useState<any>(null);
  const [stockSent, setStockSent] = useState<any>(null);
  const [err, setErr] = useState("");

  useEffect(() => {
    Promise.all([api.news(filterSym || undefined, eventType), api.stockDetail(symbol)])
      .then(([n, d]) => {
        setData(n);
        setStockSent(d.sentiment);
      })
      .catch((e) => setErr(e.message));
  }, [filterSym, eventType, symbol]);

  if (err) return <ErrorBox message={err} />;
  if (!data) return <LoadingBox />;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-bold tracking-tight">News, Announcements & Event Sentiment</h1>
          <p className="text-xs text-slate-500">
            Retrieved NSE corporate announcements, Yahoo Finance news, and Indian financial RSS feeds
          </p>
        </div>
        <div className="flex gap-2">
          <input
            value={filterSym}
            onChange={(e) => setFilterSym(e.target.value.toUpperCase())}
            placeholder="Filter symbol (e.g. RELIANCE)"
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-900"
          />
          <select
            value={eventType}
            onChange={(e) => setEventType(e.target.value)}
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-900"
          >
            <option value="all">All Event Types</option>
            <option value="quarterly_results">Quarterly Results</option>
            <option value="dividend">Dividend</option>
            <option value="mergers_acquisitions">M&A / Demerger</option>
            <option value="major_contract">Major Contract / Order</option>
            <option value="regulatory_action">Regulatory Action</option>
            <option value="management_change">Management Change</option>
            <option value="general_market_news">General Market News</option>
          </select>
        </div>
      </div>

      {stockSent && (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <StatTile label={`${symbol} Sentiment (0-100)`} value={stockSent.sentiment_score_0_100 ?? "N/A"} />
          <StatTile label="7d / 30d Mean" value={`${stockSent.sentiment_7d ?? "N/A"} / ${stockSent.sentiment_30d ?? "N/A"}`} />
          <StatTile label="Positive / Negative" value={`${stockSent.positive_count ?? 0} / ${stockSent.negative_count ?? 0}`} />
          <StatTile label="Total Articles" value={stockSent.article_count ?? 0} />
        </div>
      )}

      <Card title={`News & Corporate Events Timeline (${data.count})`}>
        {data.articles?.length ? (
          <div className="space-y-2.5">
            {data.articles.map((a: any) => (
              <div key={a.article_id} className="rounded-lg border border-slate-200 p-3 text-xs dark:border-slate-800">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="font-mono font-semibold text-indigo-500">{a.symbol}</span>
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] dark:bg-slate-800">
                      {a.event_type.replace(/_/g, " ")}
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                        a.sentiment_label === "positive"
                          ? "bg-emerald-500/15 text-emerald-500"
                          : a.sentiment_label === "negative"
                          ? "bg-rose-500/15 text-rose-500"
                          : "bg-slate-500/15 text-slate-400"
                      }`}
                    >
                      {a.sentiment_label} ({a.sentiment_score.toFixed(2)}, conf {(a.confidence * 100).toFixed(0)}%)
                    </span>
                  </div>
                  <span className="text-[11px] text-slate-400">
                    {a.source_name} • {String(a.published_at).slice(0, 16).replace("T", " ")}
                  </span>
                </div>
                <div className="mt-1.5 font-medium text-slate-900 dark:text-slate-100">{a.title}</div>
                {a.url && (
                  <a href={a.url} target="_blank" rel="noreferrer" className="mt-1 inline-block text-[11px] text-indigo-500 hover:underline">
                    Open original source →
                  </a>
                )}
              </div>
            ))}
          </div>
        ) : (
          <div className="py-8 text-center text-xs text-slate-500">No articles matched your filter.</div>
        )}
      </Card>
    </div>
  );
};
