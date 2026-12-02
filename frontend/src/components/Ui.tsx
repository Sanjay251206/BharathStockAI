import React from "react";

export const Card: React.FC<{
  title?: string;
  subtitle?: string;
  action?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}> = ({ title, subtitle, action, children, className = "" }) => (
  <div
    className={`rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900/90 ${className}`}
  >
    {(title || action) && (
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          {title && <h3 className="text-sm font-semibold tracking-tight text-slate-900 dark:text-slate-100">{title}</h3>}
          {subtitle && <p className="text-xs text-slate-500 dark:text-slate-400">{subtitle}</p>}
        </div>
        {action}
      </div>
    )}
    {children}
  </div>
);

export const StatTile: React.FC<{
  label: string;
  value: string | number;
  sub?: string;
  tone?: "neutral" | "pos" | "neg" | "warn";
}> = ({ label, value, sub, tone = "neutral" }) => {
  const toneCls =
    tone === "pos"
      ? "text-emerald-600 dark:text-emerald-400"
      : tone === "neg"
      ? "text-rose-600 dark:text-rose-400"
      : tone === "warn"
      ? "text-amber-600 dark:text-amber-400"
      : "text-slate-900 dark:text-slate-100";
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3.5 dark:border-slate-800 dark:bg-slate-900/80">
      <div className="text-xs font-medium text-slate-500 dark:text-slate-400">{label}</div>
      <div className={`mt-1 text-xl font-semibold tabular-nums ${toneCls}`}>{value}</div>
      {sub && <div className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">{sub}</div>}
    </div>
  );
};

export const RecBadge: React.FC<{ label: string }> = ({ label }) => {
  const styles: Record<string, string> = {
    "BUY CANDIDATE": "bg-emerald-500/15 text-emerald-700 border-emerald-500/30 dark:text-emerald-300",
    HOLD: "bg-sky-500/15 text-sky-700 border-sky-500/30 dark:text-sky-300",
    WATCHLIST: "bg-amber-500/15 text-amber-700 border-amber-500/30 dark:text-amber-300",
    AVOID: "bg-rose-500/15 text-rose-700 border-rose-500/30 dark:text-rose-300",
    "EXIT REVIEW": "bg-red-600/20 text-red-700 border-red-500/40 dark:text-red-300",
  };
  return (
    <span
      className={`inline-flex items-center rounded-md border px-2 py-0.5 text-[11px] font-semibold tracking-wide ${
        styles[label] || "bg-slate-500/15 text-slate-600 border-slate-500/30 dark:text-slate-300"
      }`}
    >
      {label}
    </span>
  );
};

export const RiskBadge: React.FC<{ level: string }> = ({ level }) => {
  const styles: Record<string, string> = {
    Low: "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400",
    Moderate: "bg-sky-500/10 text-sky-600 dark:text-sky-400",
    Elevated: "bg-amber-500/10 text-amber-600 dark:text-amber-400",
    High: "bg-rose-500/10 text-rose-600 dark:text-rose-400",
  };
  return (
    <span className={`inline-flex rounded px-2 py-0.5 text-xs font-medium ${styles[level] || "bg-slate-500/10 text-slate-400"}`}>
      {level}
    </span>
  );
};

export const LoadingBox: React.FC<{ text?: string }> = ({ text = "Loading research data..." }) => (
  <div className="flex h-48 items-center justify-center rounded-xl border border-dashed border-slate-300 text-sm text-slate-500 dark:border-slate-700 dark:text-slate-400">
    {text}
  </div>
);

export const ErrorBox: React.FC<{ message: string }> = ({ message }) => (
  <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-700 dark:text-rose-300">
    {message}
  </div>
);
