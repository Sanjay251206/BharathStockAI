"""Security tests for input validation, path traversal, auth guards, and HTTP headers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.app.api.routes import set_platform
from backend.app.core.security import require_local_or_token, validate_symbol_param
from backend.app.main import app
from tests.test_portfolio_backtest_and_api import _setup_workspace


def test_symbol_validation_blocks_path_traversal() -> None:
    assert validate_symbol_param("reliance") == "RELIANCE"
    assert validate_symbol_param("^nsei") == "^NSEI"
    for bad in ("../secret", "..\\secret", "TCS/../../etc", "BAD SYMBOL!", "A" * 25):
        with pytest.raises(HTTPException) as exc:
            validate_symbol_param(bad)
        assert exc.value.status_code == 400


def test_private_routes_require_token_or_loopback(monkeypatch) -> None:
    # External non-loopback request without token must be rejected with 403
    monkeypatch.delenv("BHARATSTOCK_API_TOKEN", raising=False)
    ext_req = SimpleNamespace(client=SimpleNamespace(host="203.0.113.10"))
    with pytest.raises(HTTPException) as exc:
        require_local_or_token(ext_req, authorization=None, x_api_key=None)
    assert exc.value.status_code == 403

    # When BHARATSTOCK_API_TOKEN is configured, missing/wrong token returns 401
    monkeypatch.setenv("BHARATSTOCK_API_TOKEN", "super-secret-local-token")
    local_req = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
    with pytest.raises(HTTPException) as exc2:
        require_local_or_token(local_req, authorization="Bearer wrong", x_api_key=None)
    assert exc2.value.status_code == 401

    # Valid Bearer or X-API-Key succeeds
    require_local_or_token(ext_req, authorization="Bearer super-secret-local-token", x_api_key=None)
    require_local_or_token(ext_req, authorization=None, x_api_key="super-secret-local-token")


def test_security_headers_and_endpoint_guards(tmp_path: Path, monkeypatch) -> None:
    ctx = _setup_workspace(tmp_path)
    set_platform(ctx)
    monkeypatch.setenv("BHARATSTOCK_API_TOKEN", "test-token-123")

    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.headers["x-content-type-options"] == "nosniff"
    assert r_health.headers["x-frame-options"] == "DENY"

    # Private portfolio route blocked without token
    assert client.get("/api/portfolio").status_code == 401
    # Allowed with valid token + sets Cache-Control: no-store
    r_port = client.get("/api/portfolio", headers={"Authorization": "Bearer test-token-123"})
    assert r_port.status_code == 200
    assert r_port.headers.get("cache-control") == "no-store"

    # Malicious symbol rejected with 400
    assert client.get("/api/stocks/..secret").status_code == 400
