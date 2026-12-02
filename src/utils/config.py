"""Configuration loader for BharatStock AI.

Loads YAML configuration from configs/settings.yaml and resolves all filesystem
paths relative to the project root, with optional environment variable overrides.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


def get_project_root() -> Path:
    """Return the repository root directory containing configs/."""
    env_root = os.getenv("BHARATSTOCK_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[2]


class ProjectSettings(BaseModel):
    """Top-level project metadata."""

    name: str = "BharatStock AI"
    version: str = "0.2.0"
    phase: int = 14
    timezone: str = "Asia/Kolkata"


class PathsSettings(BaseModel):
    """Filesystem and database paths (resolved relative to project root)."""

    data_raw: Path = Path("data/raw")
    data_processed: Path = Path("data/processed")
    data_features: Path = Path("data/processed/features")
    data_reference: Path = Path("data/reference")
    data_external: Path = Path("data/external")
    models_trained: Path = Path("models/trained")
    models_experiments: Path = Path("models/experiments")
    models_metadata: Path = Path("models/metadata")
    reports: Path = Path("reports")
    logs: Path = Path("logs")
    duckdb_path: Path = Path("data/processed/bharatstock.duckdb")
    sqlite_metadata_path: Path = Path("data/processed/metadata.db")


class BenchmarkIndexConfig(BaseModel):
    """Configuration for a benchmark market index."""

    symbol: str
    name: str
    source_hint: str = "yfinance_secondary"


class UniverseSettings(BaseModel):
    """Security universe discovery and filtering settings."""

    eligible_series: list[str] = Field(default_factory=lambda: ["EQ"])
    nse_equity_list_url: str = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
    local_reference_csv: Path = Path("data/reference/nse_equity_l.csv")
    pilot_symbols: list[str] = Field(default_factory=list)
    benchmark_indices: list[BenchmarkIndexConfig] = Field(default_factory=list)


class IngestionSettings(BaseModel):
    """HTTP, rate-limit, and data provider settings."""

    default_lookback_years: int = 10
    request_timeout_seconds: int = 20
    rate_limit_seconds: float = 0.6
    max_retries: int = 3
    allow_yfinance_secondary_fallback: bool = True
    nse_base_url: str = "https://www.nseindia.com"
    nse_historical_api: str = "https://www.nseindia.com/api/historical/cm/equity"
    nse_corporate_actions_api: str = "https://www.nseindia.com/api/corporates-corporateActions"
    nse_announcements_api: str = "https://www.nseindia.com/api/corporate-announcements"
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )


class ValidationSettings(BaseModel):
    """Thresholds and rules for market data validation."""

    max_single_day_abs_return_without_ca: float = 0.25
    max_trading_gap_days_warning: int = 7
    stale_data_threshold_days: int = 5
    require_positive_prices: bool = True
    require_ohlc_consistency: bool = True
    forbid_future_dates: bool = True
    forbid_mixed_adjustment: bool = True


class MLSettings(BaseModel):
    """Machine learning training, validation, and horizon settings."""

    horizons: list[int] = Field(default_factory=lambda: [5, 20, 60, 120, 252])
    random_seed: int = 42
    walk_forward_folds: int = 4
    min_train_dates: int = 250
    test_fraction: float = 0.2
    high_confidence_threshold: float = 0.58
    risk_free_rate_annual: float = 0.065


class RecommendationWeights(BaseModel):
    """Configurable weights for multi-factor research scoring."""

    fundamental: float = 0.25
    technical: float = 0.20
    quantitative: float = 0.15
    ml: float = 0.20
    sentiment: float = 0.10
    regime_risk: float = 0.10


class BacktestCostSettings(BaseModel):
    """Indian equity delivery transaction cost assumptions (fractional rates)."""

    brokerage_pct: float = 0.0003  # 0.03% (or zero-brokerage discount broker cap)
    stt_pct: float = 0.001  # 0.1% Securities Transaction Tax on delivery buy & sell
    exchange_txn_pct: float = 0.0000325  # NSE exchange transaction charge
    sebi_fee_pct: float = 0.000001  # SEBI turnover fee
    gst_on_charges_pct: float = 0.18  # 18% GST on brokerage + exchange + SEBI fees
    stamp_duty_buy_pct: float = 0.00015  # 0.015% stamp duty on delivery buy
    slippage_pct: float = 0.0005  # 5 bps market impact / slippage


class AppConfig(BaseModel):
    """Validated application configuration with resolved absolute paths."""

    project_root: Path
    project: ProjectSettings = Field(default_factory=ProjectSettings)
    paths: PathsSettings = Field(default_factory=PathsSettings)
    universe: UniverseSettings = Field(default_factory=UniverseSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    validation: ValidationSettings = Field(default_factory=ValidationSettings)
    ml: MLSettings = Field(default_factory=MLSettings)
    recommendation_weights: RecommendationWeights = Field(default_factory=RecommendationWeights)
    backtest_costs: BacktestCostSettings = Field(default_factory=BacktestCostSettings)

    def resolve_path(self, relative_or_abs: Path | str) -> Path:
        """Resolve a path relative to project_root unless already absolute."""
        p = Path(relative_or_abs)
        return p if p.is_absolute() else (self.project_root / p).resolve()

    def ensure_directories(self) -> None:
        """Create configured runtime directories if they do not exist."""
        for attr in (
            "data_raw",
            "data_processed",
            "data_features",
            "data_reference",
            "data_external",
            "models_trained",
            "models_experiments",
            "models_metadata",
            "reports",
            "logs",
        ):
            self.resolve_path(getattr(self.paths, attr)).mkdir(parents=True, exist_ok=True)
        self.resolve_path(self.paths.duckdb_path).parent.mkdir(parents=True, exist_ok=True)
        self.resolve_path(self.paths.sqlite_metadata_path).parent.mkdir(parents=True, exist_ok=True)


def load_config(config_path: str | Path | None = None, project_root: Path | None = None) -> AppConfig:
    """Load configuration from YAML + .env overrides."""
    root = (project_root or get_project_root()).resolve()
    load_dotenv(root / ".env", override=False)

    cfg_file = Path(config_path) if config_path else Path(os.getenv("BHARATSTOCK_CONFIG", "configs/settings.yaml"))
    if not cfg_file.is_absolute():
        cfg_file = (root / cfg_file).resolve()

    raw_data: dict[str, Any] = {}
    if cfg_file.exists():
        with cfg_file.open("r", encoding="utf-8") as fh:
            raw_data = yaml.safe_load(fh) or {}

    data_dir_override = os.getenv("BHARATSTOCK_DATA_DIR")
    if data_dir_override:
        paths = raw_data.setdefault("paths", {})
        base = Path(data_dir_override)
        paths["data_raw"] = str(base / "raw")
        paths["data_processed"] = str(base / "processed")
        paths["data_features"] = str(base / "processed" / "features")
        paths["data_reference"] = str(base / "reference")
        paths["data_external"] = str(base / "external")
        paths["duckdb_path"] = str(base / "processed" / "bharatstock.duckdb")
        paths["sqlite_metadata_path"] = str(base / "processed" / "metadata.db")

    ingestion = raw_data.setdefault("ingestion", {})
    if os.getenv("BHARATSTOCK_HTTP_TIMEOUT_SECONDS"):
        ingestion["request_timeout_seconds"] = int(os.environ["BHARATSTOCK_HTTP_TIMEOUT_SECONDS"])
    if os.getenv("BHARATSTOCK_RATE_LIMIT_SECONDS"):
        ingestion["rate_limit_seconds"] = float(os.environ["BHARATSTOCK_RATE_LIMIT_SECONDS"])
    if os.getenv("BHARATSTOCK_ALLOW_YFINANCE_FALLBACK"):
        ingestion["allow_yfinance_secondary_fallback"] = (
            os.environ["BHARATSTOCK_ALLOW_YFINANCE_FALLBACK"].strip().lower() in {"1", "true", "yes"}
        )

    config = AppConfig(project_root=root, **raw_data)
    config.ensure_directories()
    return config
