"""Security helpers, input validators, and local/token access guards for BharatStock AI."""

from __future__ import annotations

import hmac
import os
import re
from typing import Optional

from fastapi import Header, HTTPException, Request

_SYMBOL_RE = re.compile(r"^[A-Z0-9^][A-Z0-9^._-]{0,19}$")
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def validate_symbol_param(symbol: str) -> str:
    """Strictly validate an exchange ticker symbol to prevent path traversal or injection."""
    cleaned = symbol.strip().upper()
    if ".." in cleaned or "/" in cleaned or "\\" in cleaned or not _SYMBOL_RE.match(cleaned):
        raise HTTPException(status_code=400, detail="Invalid stock symbol format.")
    return cleaned


def require_local_or_token(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None),
) -> None:
    """Protect private portfolio, risk, and mutating routes.

    - When BHARATSTOCK_API_TOKEN is set in environment/.env, callers must present
      a matching Bearer token or X-API-Key (constant-time comparison).
    - When no token is configured, only loopback callers (127.0.0.1 / ::1) are permitted
      so private portfolio data is never exposed over external network interfaces.
    """
    expected_token = os.getenv("BHARATSTOCK_API_TOKEN", "").strip()
    if expected_token:
        presented = ""
        if authorization and authorization.lower().startswith("bearer "):
            presented = authorization[7:].strip()
        elif x_api_key:
            presented = x_api_key.strip()
        if not presented or not hmac.compare_digest(presented, expected_token):
            raise HTTPException(status_code=401, detail="Valid API token required.")
        return

    client_host = request.client.host if request.client else ""
    if client_host not in _LOOPBACK_HOSTS:
        raise HTTPException(
            status_code=403,
            detail="External access blocked: configure BHARATSTOCK_API_TOKEN or connect from localhost.",
        )
