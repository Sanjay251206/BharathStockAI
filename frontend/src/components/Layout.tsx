import React from "react";
import {
  Activity,
  BarChart3,
  Bot,
  Briefcase,
  Cpu,
  Database,
  Filter,
  FlaskConical,
  LineChart,
  Moon,
  Newspaper,
  Settings,
  ShieldAlert,
  Sparkles,
  Sun,
  TrendingUp,
} from "lucide-react";
import { PageId } from "../types/api";

interface NavItem {
  id: PageId;
  label: string;
  icon: React.ReactNode;
}

const NAV_ITEMS: NavItem[] = [
  { id: "market", label: "Market Overview", icon: <TrendingUp className="h-4 w-4" /> },
  { id: "scanner", label: "AI Stock Scanner", icon: <Filter className="h-4 w-4" /> },
  { id: "deep", label: "Stock Deep Analysis", icon: <BarChart3 className="h-4 w-4" /> },
  { id: "recommendations", label: "Recommendations", icon: <Sparkles className="h-4 w-4" /> },
  { id: "fundamentals", label: "Fundamental Analysis", icon: <Activity className="h-4 w-4" /> },
  { id: "technical", label: "Technical Analysis", icon: <LineChart className="h-4 w-4" /> },
  { id: "news", label: "News & Sentiment", icon: <Newspaper className="h-4 w-4" /> },
  { id: "portfolio", label: "Portfolio", icon: <Briefcase className="h-4 w-4" /> },
  { id: "risk", label: "Risk Management", icon: <ShieldAlert className="h-4 w-4" /> },
  { id: "backtesting", label: "Backtesting", icon: <FlaskConical className="h-4 w-4" /> },
  { id: "models", label: "Model Performance", icon: <Cpu className="h-4 w-4" /> },
  { id: "quality", label: "Data Quality", icon: <Database className="h-4 w-4" /> },
  { id: "settings", label: "Settings", icon: <Settings className="h-4 w-4" /> },
];

export const Layout: React.FC<{
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  selectedSymbol: string;
  symbols: string[];
  onSelectSymbol: (sym: string) => void;
  theme: "dark" | "light";
  onToggleTheme: () => void;
  onOpenAssistant: () => void;
  children: React.ReactNode;
}> = ({
  activePage,
  onNavigate,
  selectedSymbol,
  symbols,
  onSelectSymbol,
  theme,
  onToggleTheme,
  onOpenAssistant,
  children,
}) => {
  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      <aside className="hidden w-60 shrink-0 flex-col border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-950 lg:flex">
        <div className="border-b border-slate-200 px-4 py-4 dark:border-slate-800">
          <div className="text-base font-bold tracking-tight text-indigo-600 dark:text-indigo-400">
            BharatStock AI
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400">
            Indian Equity Research Terminal
          </div>
        </div>
        <nav className="flex-1 space-y-0.5 overflow-y-auto p-2.5">
          {NAV_ITEMS.map((item) => {
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                onClick={() => onNavigate(item.id)}
                className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs font-medium transition ${
                  active
                    ? "bg-indigo-600 text-white shadow-sm"
                    : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-900"
                }`}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>
        <div className="border-t border-slate-200 p-3 text-[10px] text-slate-500 dark:border-slate-800">
          Personal Research Only • No Auto-Trading
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-white/90 px-4 py-2.5 backdrop-blur dark:border-slate-800 dark:bg-slate-950/90">
          <div className="flex items-center gap-2 overflow-x-auto lg:hidden">
            <select
              value={activePage}
              onChange={(e) => onNavigate(e.target.value as PageId)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-900"
            >
              {NAV_ITEMS.map((n) => (
                <option key={n.id} value={n.id}>
                  {n.label}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2">
            <span className="text-xs font-medium text-slate-500">Active Symbol:</span>
            <select
              value={selectedSymbol}
              onChange={(e) => onSelectSymbol(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs font-semibold dark:border-slate-700 dark:bg-slate-900"
            >
              {(symbols.length ? symbols : ["RELIANCE"]).map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={onOpenAssistant}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
            >
              <Bot className="h-3.5 w-3.5" />
              AI Assistant
            </button>
            <button
              onClick={onToggleTheme}
              title="Toggle theme"
              className="rounded-lg border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
            >
              {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        <main className="flex-1 p-4 md:p-6">{children}</main>
      </div>
    </div>
  );
};
