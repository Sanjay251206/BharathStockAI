"""FastAPI entrypoint for BharatStock AI (Phase 11)."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes import router
from src.utils.config import load_config
from src.utils.logging_config import setup_logging

cfg = load_config()
setup_logging(cfg.resolve_path(cfg.paths.logs))

app = FastAPI(
    title="BharatStock AI API",
    version=cfg.project.version,
    description=(
        "Local-first Indian equity research, quantitative analysis, ML prediction, "
        "portfolio risk, and historical backtesting API. For personal research only."
    ),
)

allowed_origins = os.getenv(
    "BHARATSTOCK_CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allowed_origins if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

# Serve built React frontend if dist exists
frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
