import React, { useEffect, useState } from "react";
import { api } from "./api/client";
import { AssistantDrawer } from "./components/AssistantDrawer";
import { Layout } from "./components/Layout";
import { BacktestingPage } from "./pages/BacktestingPage";
import { DataQualityPage } from "./pages/DataQualityPage";
import { FundamentalsPage } from "./pages/FundamentalsPage";
import { MarketOverviewPage } from "./pages/MarketOverviewPage";
import { ModelPerformancePage } from "./pages/ModelPerformancePage";
import { NewsSentimentPage } from "./pages/NewsSentimentPage";
import { PortfolioPage } from "./pages/PortfolioPage";
import { RecommendationsPage } from "./pages/RecommendationsPage";
import { RiskManagementPage } from "./pages/RiskManagementPage";
import { ScannerPage } from "./pages/ScannerPage";
import { SettingsPage } from "./pages/SettingsPage";
import { StockDeepAnalysisPage } from "./pages/StockDeepAnalysisPage";
import { TechnicalPage } from "./pages/TechnicalPage";
import { PageId } from "./types/api";

export default function App() {
  const [page, setPage] = useState<PageId>("market");
  const [selectedSymbol, setSelectedSymbol] = useState("RELIANCE");
  const [symbols, setSymbols] = useState<string[]>([]);
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [assistantOpen, setAssistantOpen] = useState(false);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
  }, [theme]);

  useEffect(() => {
    api
      .scanner({ page: 1, page_size: 200 })
      .then((res) => {
        const syms = (res.items || []).map((i: any) => i.symbol);
        if (syms.length) {
          setSymbols(syms);
          if (!syms.includes(selectedSymbol)) setSelectedSymbol(syms[0]);
        }
      })
      .catch(() => {});
  }, []);

  const handleSelectStock = (sym: string, targetPage?: PageId) => {
    setSelectedSymbol(sym);
    if (targetPage) setPage(targetPage);
  };

  return (
    <>
      <Layout
        activePage={page}
        onNavigate={setPage}
        selectedSymbol={selectedSymbol}
        symbols={symbols}
        onSelectSymbol={setSelectedSymbol}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
        onOpenAssistant={() => setAssistantOpen(true)}
      >
        {page === "market" && <MarketOverviewPage onSelectStock={handleSelectStock} />}
        {page === "scanner" && <ScannerPage onSelectStock={handleSelectStock} />}
        {page === "deep" && <StockDeepAnalysisPage symbol={selectedSymbol} />}
        {page === "recommendations" && <RecommendationsPage onSelectStock={handleSelectStock} />}
        {page === "fundamentals" && <FundamentalsPage symbol={selectedSymbol} />}
        {page === "technical" && <TechnicalPage symbol={selectedSymbol} />}
        {page === "news" && <NewsSentimentPage symbol={selectedSymbol} />}
        {page === "portfolio" && <PortfolioPage />}
        {page === "risk" && <RiskManagementPage />}
        {page === "backtesting" && <BacktestingPage />}
        {page === "models" && <ModelPerformancePage />}
        {page === "quality" && <DataQualityPage />}
        {page === "settings" && (
          <SettingsPage theme={theme} onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))} />
        )}
      </Layout>
      <AssistantDrawer open={assistantOpen} onClose={() => setAssistantOpen(false)} />
    </>
  );
}
