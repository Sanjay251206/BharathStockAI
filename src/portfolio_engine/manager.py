"""Portfolio Management Engine (Phase 9) for BharatStock AI.

Supports manual holdings & transaction tracking in SQLite without any broker
integration or automatic order execution. Computes invested value, current market
value, realized & unrealized P&L, sector/stock allocations, historical portfolio
returns, beta, Sharpe, Sortino, max drawdown, and pairwise correlation matrix.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing.storage import StorageManager
from src.utils.config import AppConfig

TRADING_DAYS_PER_YEAR = 252.0


class PortfolioManager:
    """Manages local SQLite portfolio holdings, transactions, and analytics."""

    def __init__(self, config: AppConfig, storage: StorageManager | None = None) -> None:
        self.config = config
        self.storage = storage or StorageManager(config)
        self.sqlite_path = config.resolve_path(config.paths.sqlite_metadata_path)

    def add_or_update_holding(
        self,
        symbol: str,
        quantity: float,
        avg_buy_price: float,
        purchase_date: str,
        transaction_cost: float = 0.0,
        notes: str = "",
        record_transaction: bool = True,
    ) -> dict[str, Any]:
        """Add a new holding or add to an existing holding with weighted average cost."""
        sym = symbol.strip().upper()
        if quantity <= 0 or avg_buy_price <= 0:
            raise ValueError("Quantity and average buy price must be positive.")

        now_ts = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            existing = conn.execute(
                "SELECT * FROM portfolio_holdings WHERE symbol = ?", (sym,)
            ).fetchone()

            if existing:
                old_qty = float(existing["quantity"])
                old_avg = float(existing["avg_buy_price"])
                old_cost = float(existing["transaction_cost"])
                new_qty = old_qty + quantity
                new_avg = (old_qty * old_avg + quantity * avg_buy_price) / new_qty
                new_cost = old_cost + transaction_cost
                conn.execute(
                    """
                    UPDATE portfolio_holdings
                    SET quantity = ?, avg_buy_price = ?, purchase_date = ?, transaction_cost = ?, notes = ?, updated_at = ?
                    WHERE symbol = ?
                    """,
                    (new_qty, round(new_avg, 4), purchase_date, round(new_cost, 2), notes or existing["notes"], now_ts, sym),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO portfolio_holdings
                    (symbol, quantity, avg_buy_price, purchase_date, transaction_cost, notes, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (sym, quantity, avg_buy_price, purchase_date, transaction_cost, notes, now_ts),
                )

            if record_transaction:
                conn.execute(
                    """
                    INSERT INTO portfolio_transactions
                    (symbol, side, quantity, price, txn_date, transaction_cost, realized_pnl, notes, created_at)
                    VALUES (?, 'BUY', ?, ?, ?, ?, 0.0, ?, ?)
                    """,
                    (sym, quantity, avg_buy_price, purchase_date, transaction_cost, notes, now_ts),
                )
        return self.get_holding(sym) or {}

    def record_sell(
        self,
        symbol: str,
        quantity: float,
        sell_price: float,
        sell_date: str,
        transaction_cost: float = 0.0,
        notes: str = "",
    ) -> dict[str, Any]:
        """Record a manual sell transaction and compute realized P&L."""
        sym = symbol.strip().upper()
        if quantity <= 0 or sell_price <= 0:
            raise ValueError("Sell quantity and price must be positive.")

        now_ts = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            existing = conn.execute(
                "SELECT * FROM portfolio_holdings WHERE symbol = ?", (sym,)
            ).fetchone()
            if not existing:
                raise ValueError(f"Holding {sym} not found in portfolio.")
            old_qty = float(existing["quantity"])
            if quantity > old_qty + 1e-6:
                raise ValueError(f"Cannot sell {quantity} shares of {sym}; only {old_qty} held.")

            avg_buy = float(existing["avg_buy_price"])
            realized_pnl = (sell_price - avg_buy) * quantity - transaction_cost
            rem_qty = old_qty - quantity
            if rem_qty <= 1e-6:
                conn.execute("DELETE FROM portfolio_holdings WHERE symbol = ?", (sym,))
            else:
                conn.execute(
                    "UPDATE portfolio_holdings SET quantity = ?, updated_at = ? WHERE symbol = ?",
                    (rem_qty, now_ts, sym),
                )

            conn.execute(
                """
                INSERT INTO portfolio_transactions
                (symbol, side, quantity, price, txn_date, transaction_cost, realized_pnl, notes, created_at)
                VALUES (?, 'SELL', ?, ?, ?, ?, ?, ?, ?)
                """,
                (sym, quantity, sell_price, sell_date, transaction_cost, round(realized_pnl, 2), notes, now_ts),
            )
        return {"symbol": sym, "sold_quantity": quantity, "realized_pnl": round(realized_pnl, 2)}

    def delete_holding(self, symbol: str) -> bool:
        sym = symbol.strip().upper()
        with sqlite3.connect(self.sqlite_path) as conn:
            cur = conn.execute("DELETE FROM portfolio_holdings WHERE symbol = ?", (sym,))
            return cur.rowcount > 0

    def get_holding(self, symbol: str) -> dict[str, Any] | None:
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM portfolio_holdings WHERE symbol = ?", (symbol.upper(),)).fetchone()
            return dict(row) if row else None

    def list_holdings(self) -> list[dict[str, Any]]:
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM portfolio_holdings ORDER BY symbol").fetchall()
            return [dict(r) for r in rows]

    def list_transactions(self, limit: int = 100) -> list[dict[str, Any]]:
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM portfolio_transactions ORDER BY txn_date DESC, id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def compute_portfolio_analytics(
        self,
        sector_map: dict[str, str] | None = None,
        risk_free_rate_annual: float = 0.065,
    ) -> dict[str, Any]:
        """Compute full valuation, P&L, allocations, risk-adjusted ratios, and correlation matrix."""
        holdings = self.list_holdings()
        transactions = self.list_transactions(limit=500)
        realized_pnl_total = sum(float(t.get("realized_pnl") or 0.0) for t in transactions)

        if not holdings:
            return {
                "has_holdings": False,
                "holdings": [],
                "transactions": transactions,
                "summary": {
                    "holdings_count": 0,
                    "invested_value": 0.0,
                    "current_value": 0.0,
                    "unrealized_pnl": 0.0,
                    "unrealized_pnl_pct": 0.0,
                    "realized_pnl": round(realized_pnl_total, 2),
                },
                "sector_allocation": [],
                "correlation_matrix": {"symbols": [], "matrix": []},
                "risk_metrics": {},
            }

        sector_lookup = sector_map or {}
        # Load sector from cached fundamentals if not passed
        if not sector_lookup and self.sqlite_path.exists():
            import json
            with sqlite3.connect(self.sqlite_path) as conn:
                for sym, sec in conn.execute("SELECT symbol, sector FROM fundamentals_snapshots").fetchall():
                    if sec:
                        sector_lookup[sym] = sec

        enriched: list[dict[str, Any]] = []
        price_series: dict[str, pd.Series] = {}
        adv_map: dict[str, float] = {}

        for h in holdings:
            sym = h["symbol"]
            qty = float(h["quantity"])
            avg_buy = float(h["avg_buy_price"])
            txn_cost = float(h.get("transaction_cost") or 0.0)
            invested = qty * avg_buy + txn_cost

            df = self.storage.load_symbol_ohlcv(sym)
            curr_price = None
            latest_date = None
            if not df.empty:
                df = df.sort_values("date")
                curr_price = float(df["unadjusted_close"].iloc[-1])
                latest_date = str(df["date"].iloc[-1])
                s = pd.Series(
                    pd.to_numeric(df["adjusted_close"], errors="coerce").to_numpy(),
                    index=pd.to_datetime(df["date"]),
                    name=sym,
                ).dropna()
                if not s.empty:
                    price_series[sym] = s
                vol_s = pd.to_numeric(df["volume"], errors="coerce") * pd.to_numeric(df["unadjusted_close"], errors="coerce")
                if vol_s.notna().any():
                    adv_map[sym] = float(vol_s.tail(20).mean())

            market_val = qty * curr_price if curr_price is not None else invested
            unrealized = market_val - invested
            unrealized_pct = (unrealized / invested) if invested > 0 else 0.0

            enriched.append({
                **h,
                "sector": sector_lookup.get(sym, "Unknown"),
                "current_price": round(curr_price, 2) if curr_price is not None else None,
                "latest_date": latest_date,
                "invested_value": round(invested, 2),
                "current_value": round(market_val, 2),
                "unrealized_pnl": round(unrealized, 2),
                "unrealized_pnl_pct": round(unrealized_pct, 4),
                "adv_20d_inr": round(adv_map[sym], 2) if sym in adv_map else None,
            })

        total_invested = sum(item["invested_value"] for item in enriched)
        total_current = sum(item["current_value"] for item in enriched)
        total_unrealized = total_current - total_invested
        unrealized_pct = (total_unrealized / total_invested) if total_invested > 0 else 0.0

        for item in enriched:
            item["weight_pct"] = round(item["current_value"] / total_current, 4) if total_current > 0 else 0.0

        # Sector allocation
        sector_totals: dict[str, float] = {}
        for item in enriched:
            sec = item["sector"]
            sector_totals[sec] = sector_totals.get(sec, 0.0) + item["current_value"]
        sector_allocation = sorted(
            [
                {
                    "sector": sec,
                    "value": round(val, 2),
                    "weight_pct": round(val / total_current, 4) if total_current > 0 else 0.0,
                }
                for sec, val in sector_totals.items()
            ],
            key=lambda x: x["value"],
            reverse=True,
        )

        # Portfolio historical return series using current weights (static constant-weight proxy)
        risk_metrics: dict[str, Any] = {}
        corr_payload: dict[str, Any] = {"symbols": [], "matrix": []}

        if price_series:
            price_df = pd.DataFrame(price_series).sort_index().ffill().dropna()
            if len(price_df) >= 20:
                ret_df = price_df.pct_change().dropna()
                weight_vec = np.array(
                    [next(i["weight_pct"] for i in enriched if i["symbol"] == col) for col in ret_df.columns]
                )
                if weight_vec.sum() > 0:
                    weight_vec = weight_vec / weight_vec.sum()
                port_ret = pd.Series(ret_df.to_numpy() @ weight_vec, index=ret_df.index)

                ann_ret = float(port_ret.mean() * TRADING_DAYS_PER_YEAR)
                ann_vol = float(port_ret.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
                daily_rf = (1.0 + risk_free_rate_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
                ex = port_ret - daily_rf
                sharpe = float((ex.mean() / port_ret.std()) * np.sqrt(TRADING_DAYS_PER_YEAR)) if port_ret.std() > 0 else 0.0
                downside = np.sqrt(np.mean(np.square(np.minimum(ex, 0.0))))
                sortino = float((ex.mean() / downside) * np.sqrt(TRADING_DAYS_PER_YEAR)) if downside > 0 else 0.0

                cum = (1.0 + port_ret).cumprod()
                dd = cum / cum.cummax() - 1.0
                max_dd = float(dd.min())

                var_95 = float(np.percentile(port_ret, 5))
                var_99 = float(np.percentile(port_ret, 1))
                cvar_95 = float(port_ret[port_ret <= var_95].mean()) if (port_ret <= var_95).any() else var_95
                cvar_99 = float(port_ret[port_ret <= var_99].mean()) if (port_ret <= var_99).any() else var_99

                # Portfolio beta vs NIFTY 50
                beta = None
                bench_df = self.storage.load_symbol_ohlcv("^NSEI")
                if not bench_df.empty:
                    b_s = pd.Series(
                        pd.to_numeric(bench_df["adjusted_close"], errors="coerce").to_numpy(),
                        index=pd.to_datetime(bench_df["date"]),
                    ).pct_change().dropna()
                    aligned = pd.concat([port_ret.rename("p"), b_s.rename("b")], axis=1).dropna()
                    if len(aligned) >= 20 and aligned["b"].var() > 0:
                        beta = round(float(aligned["p"].cov(aligned["b"]) / aligned["b"].var()), 3)

                risk_metrics = {
                    "annualized_return": round(ann_ret, 4),
                    "annualized_volatility": round(ann_vol, 4),
                    "portfolio_beta": beta,
                    "sharpe_ratio": round(sharpe, 3),
                    "sortino_ratio": round(sortino, 3),
                    "max_drawdown": round(max_dd, 4),
                    "var_95_daily": round(var_95, 4),
                    "var_99_daily": round(var_99, 4),
                    "cvar_95_daily": round(cvar_95, 4),
                    "cvar_99_daily": round(cvar_99, 4),
                    "var_95_inr": round(abs(var_95) * total_current, 2),
                    "cvar_95_inr": round(abs(cvar_95) * total_current, 2),
                    "history_days": int(len(port_ret)),
                }

                corr = ret_df.corr().round(3)
                corr_payload = {
                    "symbols": list(corr.columns),
                    "matrix": corr.values.tolist(),
                }

        return {
            "has_holdings": True,
            "holdings": enriched,
            "transactions": transactions,
            "summary": {
                "holdings_count": len(enriched),
                "invested_value": round(total_invested, 2),
                "current_value": round(total_current, 2),
                "unrealized_pnl": round(total_unrealized, 2),
                "unrealized_pnl_pct": round(unrealized_pct, 4),
                "realized_pnl": round(realized_pnl_total, 2),
            },
            "sector_allocation": sector_allocation,
            "correlation_matrix": corr_payload,
            "risk_metrics": risk_metrics,
        }
