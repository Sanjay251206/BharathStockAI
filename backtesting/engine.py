"""Historical Backtesting & Strategy Evaluation Engine (Phase 10).

Implements:
- Single-stock and multi-stock long-only portfolio backtesting.
- Strict t -> t+1 execution lag (signals at close t execute at t+1 open/close).
- Explicit Indian equity delivery transaction cost model:
  brokerage, STT, NSE exchange fee, SEBI turnover fee, 18% GST, buy stamp duty, slippage.
- Strategies: sma_crossover, rsi_momentum, relative_strength, ml_walk_forward, buy_and_hold.
- Benchmarks: NIFTY 50, equal-weight Buy-and-Hold, and SMA(20/50) baseline.
- Full metrics + explicit strategy limitations & bias report.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import AppConfig, BacktestCostSettings

TRADING_DAYS_PER_YEAR = 252.0


@dataclass
class BacktestConfig:
    """Configurable strategy and execution parameters."""

    strategy: str = "sma_crossover"  # sma_crossover | rsi_momentum | relative_strength | ml_walk_forward | buy_and_hold
    symbols: list[str] | None = None
    initial_capital: float = 1_000_000.0
    max_positions: int = 5
    rebalance_every_n_sessions: int = 5
    min_holding_sessions: int = 5
    max_position_weight: float = 0.25
    stop_loss_pct: float | None = 0.12
    take_profit_pct: float | None = None
    ml_prob_threshold: float = 0.56
    start_date: str | None = None
    end_date: str | None = None


def compute_indian_delivery_cost(notional: float, side: str, costs: BacktestCostSettings) -> float:
    """Compute realistic Indian NSE equity delivery transaction cost + slippage."""
    if notional <= 0:
        return 0.0
    brokerage = notional * costs.brokerage_pct
    stt = notional * costs.stt_pct
    exchange_fee = notional * costs.exchange_txn_pct
    sebi_fee = notional * costs.sebi_fee_pct
    gst = (brokerage + exchange_fee + sebi_fee) * costs.gst_on_charges_pct
    stamp = (notional * costs.stamp_duty_buy_pct) if side.upper() == "BUY" else 0.0
    slippage = notional * costs.slippage_pct
    return float(brokerage + stt + exchange_fee + sebi_fee + gst + stamp + slippage)


def _compute_perf_metrics(
    equity_series: pd.Series,
    bench_series: pd.Series | None,
    trades: list[dict[str, Any]],
    total_costs: float,
    total_turnover: float,
    initial_capital: float,
    risk_free_rate_annual: float = 0.065,
) -> dict[str, Any]:
    if equity_series.empty or len(equity_series) < 2:
        return {}
    rets = equity_series.pct_change().dropna()
    n_days = len(rets)
    years = max(n_days / TRADING_DAYS_PER_YEAR, 1e-6)
    total_ret = float(equity_series.iloc[-1] / equity_series.iloc[0] - 1.0)
    cagr = float((equity_series.iloc[-1] / equity_series.iloc[0]) ** (1.0 / years) - 1.0)
    ann_vol = float(rets.std() * np.sqrt(TRADING_DAYS_PER_YEAR))

    daily_rf = (1.0 + risk_free_rate_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    ex = rets - daily_rf
    sharpe = float((ex.mean() / rets.std()) * np.sqrt(TRADING_DAYS_PER_YEAR)) if rets.std() > 0 else 0.0
    downside = np.sqrt(np.mean(np.square(np.minimum(ex, 0.0))))
    sortino = float((ex.mean() / downside) * np.sqrt(TRADING_DAYS_PER_YEAR)) if downside > 0 else 0.0

    dd = equity_series / equity_series.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    closed = [t for t in trades if t.get("side") == "SELL" and t.get("net_pnl") is not None]
    wins = [t["net_pnl"] for t in closed if t["net_pnl"] > 0]
    losses = [t["net_pnl"] for t in closed if t["net_pnl"] <= 0]
    win_rate = float(len(wins) / len(closed)) if closed else 0.0
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = float(gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)
    avg_gain = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0

    bench_ret = None
    excess_ret = None
    if bench_series is not None and len(bench_series) >= 2:
        bench_ret = float(bench_series.iloc[-1] / bench_series.iloc[0] - 1.0)
        excess_ret = total_ret - bench_ret

    return {
        "total_return": round(total_ret, 4),
        "cagr": round(cagr, 4),
        "annualized_volatility": round(ann_vol, 4),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "max_drawdown": round(max_dd, 4),
        "calmar_ratio": round(calmar, 3),
        "total_trades": len(closed),
        "win_rate": round(win_rate, 4),
        "profit_factor": round(profit_factor, 3) if profit_factor != float("inf") else 99.0,
        "avg_gain_inr": round(avg_gain, 2),
        "avg_loss_inr": round(avg_loss, 2),
        "turnover_ratio": round(total_turnover / max(initial_capital, 1.0), 3),
        "total_transaction_costs_inr": round(total_costs, 2),
        "benchmark_total_return": round(bench_ret, 4) if bench_ret is not None else None,
        "benchmark_excess_return": round(excess_ret, 4) if excess_ret is not None else None,
    }


class BacktestEngine:
    """Runs bias-controlled historical backtests over feature panels and benchmarks."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.sqlite_path = config.resolve_path(config.paths.sqlite_metadata_path)

    def run_backtest(
        self,
        feature_panel: pd.DataFrame,
        benchmark_df: pd.DataFrame | None = None,
        bt_cfg: BacktestConfig | None = None,
        ml_oos_probs: pd.DataFrame | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Run a chronological long-only backtest with t -> t+1 execution lag and Indian costs."""
        cfg = bt_cfg or BacktestConfig()
        if feature_panel.empty:
            raise ValueError("Feature panel is empty; cannot run backtest.")

        df = feature_panel.copy()
        if cfg.symbols:
            sym_set = {s.upper() for s in cfg.symbols}
            df = df[df["symbol"].isin(sym_set)].copy()
        if cfg.start_date:
            df = df[df["date"] >= cfg.start_date].copy()
        if cfg.end_date:
            df = df[df["date"] <= cfg.end_date].copy()

        if df.empty:
            raise ValueError("No rows match the selected backtest symbols/date range.")

        if ml_oos_probs is not None and not ml_oos_probs.empty:
            df = df.merge(ml_oos_probs[["symbol", "date", "ml_prob"]], on=["symbol", "date"], how="left")

        df = df.sort_values(["date", "symbol"]).reset_index(drop=True)
        dates = sorted(df["date"].unique())
        if len(dates) < 15:
            raise ValueError("Insufficient trading sessions (<15) for backtesting.")

        # Pivot price and signal tables
        price_mat = df.pivot(index="date", columns="symbol", values="adjusted_close").reindex(dates)
        signal_scores = self._compute_signal_matrix(df, dates, cfg)
        # Shift signals by 1 day: signal observed at close t executes at t+1! (Prevents look-ahead bias)
        lagged_scores = signal_scores.shift(1)

        # Align benchmark (^NSEI)
        bench_series: pd.Series | None = None
        if benchmark_df is not None and not benchmark_df.empty:
            b = benchmark_df[["date", "adjusted_close"]].drop_duplicates("date").set_index("date")["adjusted_close"]
            bench_series = pd.to_numeric(b, errors="coerce").reindex(dates).ffill().bfill()

        # Simulation state
        cash = float(cfg.initial_capital)
        positions: dict[str, dict[str, Any]] = {}  # sym -> {shares, entry_price, entry_date, entry_idx, entry_cost}
        equity_curve: list[dict[str, Any]] = []
        trades: list[dict[str, Any]] = []
        total_costs = 0.0
        total_turnover = 0.0
        costs_cfg = self.config.backtest_costs

        for idx, dt in enumerate(dates):
            px_row = price_mat.loc[dt]
            sig_row = lagged_scores.loc[dt]

            # 1. Stop-loss / take-profit checks on existing positions (using lagged/prev-day breach or end-of-day check)
            to_exit: list[tuple[str, str]] = []
            for sym, pos in positions.items():
                px = px_row.get(sym)
                if pd.isna(px) or px <= 0:
                    continue
                ret_since_entry = float(px) / pos["entry_price"] - 1.0
                held_days = idx - pos["entry_idx"]
                if cfg.stop_loss_pct is not None and ret_since_entry <= -abs(cfg.stop_loss_pct):
                    to_exit.append((sym, "stop_loss"))
                elif cfg.take_profit_pct is not None and ret_since_entry >= abs(cfg.take_profit_pct):
                    to_exit.append((sym, "take_profit"))
                elif idx % max(1, cfg.rebalance_every_n_sessions) == 0 and held_days >= cfg.min_holding_sessions:
                    s_val = sig_row.get(sym)
                    if cfg.strategy != "buy_and_hold" and (pd.isna(s_val) or float(s_val) <= 0.0):
                        to_exit.append((sym, "signal_exit"))

            for sym, reason in to_exit:
                px = float(px_row[sym])
                pos = positions.pop(sym)
                gross = pos["shares"] * px
                fee = compute_indian_delivery_cost(gross, "SELL", costs_cfg)
                net = gross - fee
                cash += net
                total_costs += fee
                total_turnover += gross
                net_pnl = net - (pos["shares"] * pos["entry_price"] + pos["entry_cost"])
                trades.append({
                    "symbol": sym,
                    "side": "SELL",
                    "date": dt,
                    "price": round(px, 2),
                    "shares": round(pos["shares"], 4),
                    "gross_value": round(gross, 2),
                    "cost_inr": round(fee, 2),
                    "net_pnl": round(net_pnl, 2),
                    "reason": reason,
                })

            # 2. Entry / Rebalance on scheduled dates
            is_rebal = (idx == 1) or (idx > 0 and idx % max(1, cfg.rebalance_every_n_sessions) == 0)
            if is_rebal and len(positions) < cfg.max_positions:
                candidates = []
                for sym in price_mat.columns:
                    if sym in positions:
                        continue
                    px = px_row.get(sym)
                    s_val = sig_row.get(sym)
                    if pd.notna(px) and px > 0 and pd.notna(s_val) and float(s_val) > 0.0:
                        candidates.append((sym, float(s_val), float(px)))
                candidates.sort(key=lambda x: x[1], reverse=True)

                slots = cfg.max_positions - len(positions)
                port_val_now = cash + sum(
                    pos["shares"] * float(px_row[s])
                    for s, pos in positions.items()
                    if pd.notna(px_row.get(s))
                )
                target_alloc = min(cfg.max_position_weight * port_val_now, cash / max(1, slots))

                for sym, sc, px in candidates[:slots]:
                    if target_alloc < 1000.0 or cash < 1000.0:
                        break
                    # Leave headroom for transaction costs
                    alloc_gross = min(target_alloc, cash * 0.995)
                    fee = compute_indian_delivery_cost(alloc_gross, "BUY", costs_cfg)
                    if alloc_gross + fee > cash:
                        alloc_gross = cash / (1.0 + fee / max(alloc_gross, 1.0))
                        fee = compute_indian_delivery_cost(alloc_gross, "BUY", costs_cfg)
                    shares = alloc_gross / px
                    cash -= (alloc_gross + fee)
                    total_costs += fee
                    total_turnover += alloc_gross
                    positions[sym] = {
                        "shares": shares,
                        "entry_price": px,
                        "entry_date": dt,
                        "entry_idx": idx,
                        "entry_cost": fee,
                    }
                    trades.append({
                        "symbol": sym,
                        "side": "BUY",
                        "date": dt,
                        "price": round(px, 2),
                        "shares": round(shares, 4),
                        "gross_value": round(alloc_gross, 2),
                        "cost_inr": round(fee, 2),
                        "net_pnl": None,
                        "reason": f"{cfg.strategy}_entry",
                    })

            # Mark-to-market equity at date dt
            holdings_val = sum(
                pos["shares"] * float(px_row[s])
                for s, pos in positions.items()
                if pd.notna(px_row.get(s))
            )
            eq = cash + holdings_val
            b_norm = (
                float(bench_series.loc[dt] / bench_series.iloc[0] * cfg.initial_capital)
                if bench_series is not None and pd.notna(bench_series.loc[dt]) and bench_series.iloc[0] > 0
                else None
            )
            equity_curve.append({
                "date": dt,
                "equity": round(eq, 2),
                "benchmark_equity": round(b_norm, 2) if b_norm is not None else None,
                "open_positions": len(positions),
            })

        eq_df = pd.DataFrame(equity_curve)
        eq_s = eq_df.set_index("date")["equity"]
        eq_df["drawdown"] = (eq_s / eq_s.cummax() - 1.0).round(4).values

        # Equal-weight Buy & Hold baseline across same symbols
        bh_norm = (price_mat / price_mat.ffill().bfill().iloc[0]).mean(axis=1) * cfg.initial_capital
        eq_df["buy_and_hold_equity"] = bh_norm.round(2).values

        metrics = _compute_perf_metrics(
            equity_series=eq_s,
            bench_series=bench_series,
            trades=trades,
            total_costs=total_costs,
            total_turnover=total_turnover,
            initial_capital=cfg.initial_capital,
            risk_free_rate_annual=self.config.ml.risk_free_rate_annual,
        )
        bh_metrics = _compute_perf_metrics(
            equity_series=bh_norm,
            bench_series=bench_series,
            trades=[],
            total_costs=0.0,
            total_turnover=cfg.initial_capital,
            initial_capital=cfg.initial_capital,
            risk_free_rate_annual=self.config.ml.risk_free_rate_annual,
        )

        # Also compute simple SMA(20/50) baseline if running another strategy
        sma_baseline = None
        if cfg.strategy != "sma_crossover":
            sma_res = self.run_backtest(
                feature_panel=feature_panel,
                benchmark_df=benchmark_df,
                bt_cfg=BacktestConfig(
                    strategy="sma_crossover",
                    symbols=cfg.symbols,
                    initial_capital=cfg.initial_capital,
                    max_positions=cfg.max_positions,
                    rebalance_every_n_sessions=cfg.rebalance_every_n_sessions,
                    start_date=cfg.start_date,
                    end_date=cfg.end_date,
                ),
                persist=False,
            )
            sma_baseline = sma_res["metrics"]

        limitations = [
            "Bias control: Signals at close t are strictly lagged (t -> t+1) so future bars never leak into entry/exit decisions.",
            "Survivorship bias warning: Running on currently active NSE symbols excludes historical delisted/suspended names unless historical snapshots are provided.",
            "Execution model: Assumes fills at adjusted close t+1 with configurable slippage (5 bps) and full Indian delivery costs (STT 0.1%, stamp duty, GST, brokerage).",
            "Past simulated performance (even walk-forward) does not guarantee future returns.",
        ]

        backtest_id = datetime.now(timezone.utc).strftime("bt_%Y%m%dT%H%M%SZ")
        result = {
            "backtest_id": backtest_id,
            "config": asdict(cfg),
            "cost_assumptions": self.config.backtest_costs.model_dump(),
            "metrics": metrics,
            "benchmarks": {
                "buy_and_hold": bh_metrics,
                "sma_crossover_baseline": sma_baseline,
            },
            "equity_curve": eq_df.to_dict(orient="records"),
            "trades": trades[-200:],
            "limitations": limitations,
        }

        if persist:
            self._save_backtest(backtest_id, cfg.strategy, result["config"], metrics)
        return result

    def _compute_signal_matrix(
        self,
        df: pd.DataFrame,
        dates: list[str],
        cfg: BacktestConfig,
    ) -> pd.DataFrame:
        """Compute unlagged signal score (>0 = eligible long, <=0 = exit/cash) at close t."""
        strat = cfg.strategy
        if strat == "buy_and_hold":
            mat = df.pivot(index="date", columns="symbol", values="adjusted_close").reindex(dates)
            return mat.notna().astype(float)

        if strat == "sma_crossover":
            s20_50 = df.pivot(index="date", columns="symbol", values="sma_20_50_cross").reindex(dates)
            p_200 = df.pivot(index="date", columns="symbol", values="price_to_sma_200").reindex(dates)
            return s20_50.where((s20_50 > 0) & (p_200.fillna(0.0) >= -0.02), -1.0)

        if strat == "rsi_momentum":
            rsi = df.pivot(index="date", columns="symbol", values="rsi_14").reindex(dates)
            ret20 = df.pivot(index="date", columns="symbol", values="ret_20d").reindex(dates)
            # Enter/hold on constructive momentum (RSI 50-72 and positive 20d return)
            score = (rsi - 50.0) / 20.0 + ret20.fillna(0.0) * 5.0
            return score.where((rsi >= 50.0) & (rsi <= 74.0) & (ret20 > 0.0), -1.0)

        if strat == "relative_strength":
            rs60 = df.pivot(index="date", columns="symbol", values="relative_strength_60d").reindex(dates)
            p_50 = df.pivot(index="date", columns="symbol", values="price_to_sma_50").reindex(dates)
            return rs60.where((rs60 > 0.02) & (p_50 > 0.0), -1.0)

        if strat == "ml_walk_forward" and "ml_prob" in df.columns:
            probs = df.pivot(index="date", columns="symbol", values="ml_prob").reindex(dates)
            return (probs - cfg.ml_prob_threshold).where(probs >= cfg.ml_prob_threshold, -1.0)

        # Fallback: trend + relative strength blend
        s20 = df.pivot(index="date", columns="symbol", values="price_to_sma_20").reindex(dates)
        return s20.where(s20 > 0.0, -1.0)

    def _save_backtest(
        self,
        backtest_id: str,
        strategy_name: str,
        cfg_dict: dict[str, Any],
        metrics: dict[str, Any],
    ) -> None:
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO backtest_runs
                (backtest_id, strategy_name, created_at, config_json, metrics_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    backtest_id,
                    strategy_name,
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps(cfg_dict, default=str),
                    json.dumps(metrics, default=str),
                ),
            )
