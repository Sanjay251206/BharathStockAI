"""Pydantic request and response schemas for BharatStock AI FastAPI."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class HoldingCreateRequest(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=25)
    quantity: float = Field(..., gt=0)
    avg_buy_price: float = Field(..., gt=0)
    purchase_date: str = Field(..., min_length=8, max_length=20)
    transaction_cost: float = Field(default=0.0, ge=0)
    notes: str = Field(default="", max_length=500)


class HoldingSellRequest(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=25)
    quantity: float = Field(..., gt=0)
    sell_price: float = Field(..., gt=0)
    sell_date: str = Field(..., min_length=8, max_length=20)
    transaction_cost: float = Field(default=0.0, ge=0)
    notes: str = Field(default="", max_length=500)


class BacktestRequest(BaseModel):
    strategy: str = Field(default="sma_crossover")
    symbols: Optional[list[str]] = None
    initial_capital: float = Field(default=1_000_000.0, gt=1000)
    max_positions: int = Field(default=5, ge=1, le=25)
    rebalance_every_n_sessions: int = Field(default=5, ge=1, le=60)
    min_holding_sessions: int = Field(default=5, ge=1, le=60)
    max_position_weight: float = Field(default=0.25, gt=0.05, le=1.0)
    stop_loss_pct: Optional[float] = Field(default=0.12, gt=0.01, le=0.5)
    take_profit_pct: Optional[float] = Field(default=None, gt=0.01, le=2.0)
    ml_prob_threshold: float = Field(default=0.56, gt=0.4, le=0.95)
    start_date: Optional[str] = None
    end_date: Optional[str] = None


class WeightsUpdateRequest(BaseModel):
    fundamental: float = Field(..., ge=0.0, le=1.0)
    technical: float = Field(..., ge=0.0, le=1.0)
    quantitative: float = Field(..., ge=0.0, le=1.0)
    ml: float = Field(..., ge=0.0, le=1.0)
    sentiment: float = Field(..., ge=0.0, le=1.0)
    regime_risk: float = Field(..., ge=0.0, le=1.0)


class AssistantQueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)


class DataRefreshRequest(BaseModel):
    symbols: Optional[list[str]] = None
    years: Optional[int] = Field(default=None, ge=1, le=15)
    try_nse_official: bool = False
    fetch_fundamentals: bool = True
    fetch_news: bool = True
    train_models: bool = False
