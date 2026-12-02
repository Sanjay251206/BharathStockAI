"""Rate-limited NSE official HTTP client with session warm-up and failure logging.

Note: NSE web endpoints require an initial homepage/cookie warm-up and browser-like
headers, and may still enforce anti-bot protection or rate limits. All HTTP failures
are logged transparently and never masked with fabricated data.
"""

from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from typing import Any

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.utils.config import IngestionSettings

logger = logging.getLogger("bharatstock.data_ingestion.nse_client")


class NSEClientError(RuntimeError):
    """Raised when an NSE official endpoint cannot be reached or parsed."""


class NSEClient:
    """Polite, rate-limited HTTP client for NSE India public endpoints."""

    def __init__(self, settings: IngestionSettings) -> None:
        self.settings = settings
        self._session = requests.Session()
        self._session.headers.update(
            {
                "User-Agent": settings.user_agent,
                "Accept": "application/json, text/plain, */*",
                "Accept-Language": "en-US,en;q=0.9",
                "Accept-Encoding": "gzip, deflate, br",
                "Referer": settings.nse_base_url,
                "Connection": "keep-alive",
            }
        )
        self._last_request_ts: float = 0.0
        self._cookies_warmed: bool = False

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        wait_for = self.settings.rate_limit_seconds - elapsed
        if wait_for > 0:
            time.sleep(wait_for)
        self._last_request_ts = time.monotonic()

    def warm_up_cookies(self, force: bool = False) -> None:
        """Visit NSE homepage to initialize session cookies required by API routes."""
        if self._cookies_warmed and not force:
            return
        self._throttle()
        try:
            resp = self._session.get(
                self.settings.nse_base_url,
                timeout=self.settings.request_timeout_seconds,
            )
            resp.raise_for_status()
            self._cookies_warmed = True
            logger.debug("NSE session cookies initialized (status=%s)", resp.status_code)
        except requests.RequestException as exc:
            logger.warning("NSE cookie warm-up failed: %s", exc)
            raise NSEClientError(f"NSE cookie warm-up failed: {exc}") from exc

    def download_text(self, url: str) -> str:
        """Download plain text / CSV from an NSE archives endpoint."""
        self._throttle()
        try:
            resp = self._session.get(url, timeout=self.settings.request_timeout_seconds)
            resp.raise_for_status()
            return resp.text
        except requests.RequestException as exc:
            logger.error("Failed to download %s: %s", url, exc)
            raise NSEClientError(f"Failed to download {url}: {exc}") from exc

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        retry=retry_if_exception_type(NSEClientError),
    )
    def _get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        self.warm_up_cookies()
        self._throttle()
        try:
            resp = self._session.get(
                url,
                params=params,
                timeout=self.settings.request_timeout_seconds,
            )
            if resp.status_code in (401, 403):
                # Refresh cookies once on auth/session expiry
                self.warm_up_cookies(force=True)
                self._throttle()
                resp = self._session.get(
                    url,
                    params=params,
                    timeout=self.settings.request_timeout_seconds,
                )
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict):
                raise NSEClientError(f"Unexpected JSON payload type from {url}: {type(payload)}")
            return payload
        except (requests.RequestException, ValueError) as exc:
            logger.warning("NSE API request failed for %s params=%s: %s", url, params, exc)
            raise NSEClientError(f"NSE API request failed: {exc}") from exc

    def fetch_historical_equity(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        series: str = "EQ",
        chunk_days: int = 180,
    ) -> list[dict[str, Any]]:
        """Fetch daily historical equity records from NSE API in date chunks."""
        all_rows: list[dict[str, Any]] = []
        cursor = start_date
        while cursor <= end_date:
            chunk_end = min(cursor + timedelta(days=chunk_days - 1), end_date)
            params = {
                "symbol": symbol,
                "series": f'["{series}"]',
                "from": cursor.strftime("%d-%m-%Y"),
                "to": chunk_end.strftime("%d-%m-%Y"),
            }
            payload = self._get_json(self.settings.nse_historical_api, params=params)
            rows = payload.get("data", [])
            if isinstance(rows, list):
                all_rows.extend(rows)
            cursor = chunk_end + timedelta(days=1)
        return all_rows

    def fetch_corporate_actions(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
    ) -> list[dict[str, Any]]:
        """Fetch corporate action disclosures for a symbol from NSE API."""
        params = {
            "index": "equities",
            "symbol": symbol,
            "from_date": start_date.strftime("%d-%m-%Y"),
            "to_date": end_date.strftime("%d-%m-%Y"),
        }
        try:
            self.warm_up_cookies()
            self._throttle()
            resp = self._session.get(
                self.settings.nse_corporate_actions_api,
                params=params,
                timeout=self.settings.request_timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list):
                return data
            if isinstance(data, dict) and isinstance(data.get("data"), list):
                return data["data"]
            return []
        except (requests.RequestException, ValueError, NSEClientError) as exc:
            logger.warning("Corporate actions fetch failed for %s: %s", symbol, exc)
            raise NSEClientError(f"Corporate actions fetch failed for {symbol}: {exc}") from exc

    def fetch_corporate_announcements(
        self,
        symbol: str,
        from_date: date | None = None,
        to_date: date | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch official NSE corporate announcements for a symbol."""
        params: dict[str, Any] = {"index": "equities", "symbol": symbol.upper()}
        if from_date and to_date:
            params["from_date"] = from_date.strftime("%d-%m-%Y")
            params["to_date"] = to_date.strftime("%d-%m-%Y")
        try:
            self.warm_up_cookies()
            self._throttle()
            resp = self._session.get(
                self.settings.nse_announcements_api,
                params=params,
                timeout=self.settings.request_timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list):
                return data
            if isinstance(data, dict) and isinstance(data.get("data"), list):
                return data["data"]
            return []
        except (requests.RequestException, ValueError, NSEClientError) as exc:
            logger.warning("Corporate announcements fetch failed for %s: %s", symbol, exc)
            raise NSEClientError(f"Corporate announcements fetch failed for {symbol}: {exc}") from exc
