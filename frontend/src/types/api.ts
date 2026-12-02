export type PageId =
  | "market"
  | "scanner"
  | "deep"
  | "recommendations"
  | "fundamentals"
  | "technical"
  | "news"
  | "portfolio"
  | "risk"
  | "backtesting"
  | "models"
  | "quality"
  | "settings";

export interface StockRecord {
  symbol: string;
  company_name: string;
  sector: string;
  industry: string;
  market_cap?: number | null;
  as_of_date: string;
  current_price: number;
  adjusted_close: number;
  ret_1d?: number | null;
  ret_20d?: number | null;
  ret_60d?: number | null;
  relative_volume_20?: number | null;
  rsi_14?: number | null;
  macd_hist?: number | null;
  trend_direction?: number | null;
  ann_volatility?: number | null;
  sharpe_ratio?: number | null;
  max_drawdown?: number | null;
  relative_strength_60d?: number | null;
  pe_trailing?: number | null;
  pb?: number | null;
  roe?: number | null;
  roce?: number | null;
  revenue_yoy?: number | null;
  profit_yoy?: number | null;
  debt_to_equity?: number | null;
  fundamental_score?: number | null;
  technical_score?: number | null;
  quantitative_score?: number | null;
  ml_score?: number | null;
  ml_prob_positive?: number | null;
  ml_expected_return?: number | null;
  sentiment_score?: number | null;
  overall_research_score: number;
  recommendation: string;
  risk_level: string;
  valuation_status: string;
  data_quality_passed: boolean;
  is_stale: boolean;
}
