"""News, Corporate Announcements, Sentiment & Event Intelligence Engine (Phase 5).

Collects publicly accessible news and corporate announcements from:
1. Official NSE corporate announcements endpoint (when reachable).
2. Public Yahoo Finance ticker news & Google News RSS for Indian equities.

Performs:
- Deterministic duplicate article removal.
- Entity / ticker mapping.
- Financial sentiment scoring (optional local FinBERT if installed & cached,
  plus fast deterministic Indian financial lexicon analyzer).
- Event classification (quarterly results, dividends, M&A, buybacks, order wins,
  promoter pledging, regulatory actions, litigation, credit ratings, governance).
- 7-day, 30-day, and recent sentiment aggregation.

Never fabricates articles when external feeds are unavailable.
"""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote_plus

import feedparser
import yfinance as yf

from src.data_ingestion.nse_client import NSEClient, NSEClientError
from src.utils.config import AppConfig

logger = logging.getLogger("bharatstock.sentiment_engine")

POSITIVE_LEXICON: dict[str, float] = {
    "beat": 1.3,
    "beats": 1.3,
    "surge": 1.2,
    "surged": 1.2,
    "rally": 1.1,
    "rallies": 1.1,
    "growth": 0.9,
    "profit": 0.8,
    "profits": 0.8,
    "strong": 0.9,
    "outperform": 1.2,
    "upgrade": 1.3,
    "upgraded": 1.3,
    "buyback": 1.1,
    "dividend": 0.8,
    "order": 0.8,
    "orders": 0.8,
    "contract": 0.9,
    "contracts": 0.9,
    "expansion": 0.9,
    "record": 0.9,
    "robust": 1.0,
    "bullish": 1.1,
    "approval": 0.9,
    "approved": 0.9,
    "gain": 0.8,
    "gains": 0.8,
    "margin": 0.5,
    "rebound": 0.9,
    "win": 1.1,
    "wins": 1.1,
    "won": 1.1,
    "partnership": 0.8,
    "debt-free": 1.1,
    "momentum": 0.7,
    "upside": 0.9,
    "positive": 0.9,
}

NEGATIVE_LEXICON: dict[str, float] = {
    "miss": -1.3,
    "missed": -1.3,
    "misses": -1.3,
    "slump": -1.3,
    "drop": -1.0,
    "drops": -1.0,
    "fall": -1.0,
    "falls": -1.0,
    "plunge": -1.4,
    "decline": -1.0,
    "loss": -1.2,
    "losses": -1.2,
    "weak": -1.0,
    "downgrade": -1.4,
    "downgraded": -1.4,
    "underperform": -1.2,
    "penalty": -1.3,
    "fine": -1.2,
    "fined": -1.2,
    "investigation": -1.4,
    "probe": -1.3,
    "fraud": -1.8,
    "default": -1.8,
    "resignation": -1.2,
    "resigns": -1.2,
    "litigation": -1.2,
    "lawsuit": -1.3,
    "pledge": -0.9,
    "pledged": -0.9,
    "pledging": -1.0,
    "warning": -1.1,
    "concern": -0.9,
    "concerns": -0.9,
    "cut": -0.9,
    "cuts": -0.9,
    "bearish": -1.1,
    "selloff": -1.2,
    "delay": -0.8,
    "risk": -0.5,
    "negative": -0.9,
}

NEGATORS = {"no", "not", "never", "neither", "without", "fails", "failed"}

EVENT_PATTERNS: list[tuple[str, float, list[str]]] = [
    ("auditor_resignation", 0.95, ["auditor resign", "resignation of auditor"]),
    ("governance_concern", 0.90, ["governance", "forensic", "fraud", "whistleblower", "sebi show cause"]),
    ("regulatory_action", 0.85, ["sebi", "rbi", "penalty", "regulatory", "show cause", "compliance order"]),
    ("promoter_pledging", 0.80, ["pledge", "pledging", "encumbrance"]),
    ("litigation", 0.75, ["litigation", "lawsuit", "court", "tribunal", "nclt", "arbitration"]),
    ("credit_rating", 0.75, ["credit rating", "crisil", "icra", "care ratings", "fitch", "moody"]),
    ("management_change", 0.70, ["ceo", "cfo", "managing director", "resign", "appoint", "board change"]),
    ("mergers_acquisitions", 0.80, ["merger", "acquisition", "acquire", "takeover", "demerger", "amalgamation"]),
    ("share_buyback", 0.75, ["buyback", "buy-back", "repurchase"]),
    ("fundraising", 0.70, ["qip", "rights issue", "fundraising", "preferential", "ncd", "debenture"]),
    ("major_contract", 0.75, ["order win", "wins order", "contract", "bagged order", "loa", "awarded"]),
    ("quarterly_results", 0.85, ["q1", "q2", "q3", "q4", "quarterly result", "financial result", "earnings"]),
    ("dividend", 0.65, ["dividend", "interim dividend", "final dividend"]),
]


def classify_event(text: str) -> tuple[str, float]:
    """Classify financial news/announcement into canonical event category and importance (0-1)."""
    lower = text.lower()
    for event_type, importance, keywords in EVENT_PATTERNS:
        if any(kw in lower for kw in keywords):
            return event_type, importance
    return "general_market_news", 0.35


def score_financial_text(text: str) -> dict[str, Any]:
    """Score sentiment of financial headline/summary (-1 to +1) with label & confidence."""
    tokens = re.findall(r"[a-zA-Z\-]+", text.lower())
    raw_score = 0.0
    hits = 0
    for i, tok in enumerate(tokens):
        val = POSITIVE_LEXICON.get(tok)
        if val is None:
            val = NEGATIVE_LEXICON.get(tok)
        if val is not None:
            # Flip polarity if negated within previous 2 tokens
            prev_window = set(tokens[max(0, i - 2) : i])
            if prev_window & NEGATORS:
                val = -0.8 * val
            raw_score += val
            hits += 1

    if hits == 0:
        return {"label": "neutral", "score": 0.0, "confidence": 0.55}

    norm = float(max(-1.0, min(1.0, raw_score / (hits ** 0.65 * 1.4))))
    if norm >= 0.15:
        label = "positive"
    elif norm <= -0.15:
        label = "negative"
    else:
        label = "neutral"
    conf = round(float(min(0.95, 0.55 + abs(norm) * 0.40)), 3)
    return {"label": label, "score": round(norm, 4), "confidence": conf}


def _normalize_title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower())[:80]


def _parse_dt(raw: Any) -> datetime:
    if isinstance(raw, (int, float)):
        try:
            return datetime.fromtimestamp(float(raw), tz=timezone.utc)
        except (ValueError, OSError):
            pass
    if isinstance(raw, str) and raw.strip():
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
        try:
            from email.utils import parsedate_to_datetime
            dt = parsedate_to_datetime(raw)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except Exception:  # noqa: BLE001
            pass
    return datetime.now(timezone.utc)


class NewsSentimentEngine:
    """Fetches, deduplicates, classifies, stores, and aggregates stock news & announcements."""

    def __init__(self, config: AppConfig, nse_client: NSEClient | None = None) -> None:
        self.config = config
        self.sqlite_path = config.resolve_path(config.paths.sqlite_metadata_path)
        self.nse_client = nse_client or NSEClient(config.ingestion)

    def fetch_and_analyze(self, symbol: str, company_name: str | None = None, force_refresh: bool = False) -> dict[str, Any]:
        """Retrieve news & announcements for a symbol, analyze sentiment, store in SQLite, and summarize."""
        sym = symbol.upper()
        if not force_refresh:
            cached = self._load_articles(sym)
            if cached:
                return self.summarize_articles(sym, cached)

        retrieval_ts = datetime.now(timezone.utc).isoformat()
        collected: list[dict[str, Any]] = []

        # 1. NSE official corporate announcements (best effort)
        try:
            nse_rows = self.nse_client.fetch_corporate_announcements(sym)
            for r in nse_rows[:15]:
                title = str(r.get("desc") or r.get("sm_name") or r.get("subject") or "").strip()
                if not title:
                    continue
                summary = str(r.get("attchmntText") or r.get("smIndustry") or "").strip()
                pub_dt = _parse_dt(r.get("an_dt") or r.get("sort_date"))
                url = str(r.get("attchmntFile") or "")
                collected.append(
                    self._build_article_record(
                        symbol=sym,
                        title=title,
                        summary=summary,
                        source_name="NSE Corporate Announcements",
                        url=url,
                        published_at=pub_dt.isoformat(),
                        retrieval_timestamp=retrieval_ts,
                    )
                )
        except NSEClientError as exc:
            logger.debug("NSE announcements unavailable for %s: %s", sym, exc)

        # 2. yfinance ticker news
        yf_ticker = sym if sym.endswith(".NS") or sym.endswith(".BO") else f"{sym}.NS"
        try:
            items = yf.Ticker(yf_ticker).news or []
            for item in items[:15]:
                content = item.get("content") if isinstance(item.get("content"), dict) else item
                title = str(content.get("title") or item.get("title") or "").strip()
                if not title:
                    continue
                summary = str(content.get("summary") or item.get("summary") or "").strip()
                provider = content.get("provider") or {}
                src_name = str(provider.get("displayName") if isinstance(provider, dict) else item.get("publisher") or "Yahoo Finance")
                canon = content.get("canonicalUrl") or {}
                url = str(canon.get("url") if isinstance(canon, dict) else item.get("link") or "")
                pub_raw = content.get("pubDate") or item.get("providerPublishTime")
                pub_dt = _parse_dt(pub_raw)
                collected.append(
                    self._build_article_record(
                        symbol=sym,
                        title=title,
                        summary=summary,
                        source_name=src_name,
                        url=url,
                        published_at=pub_dt.isoformat(),
                        retrieval_timestamp=retrieval_ts,
                    )
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("yfinance news unavailable for %s: %s", sym, exc)

        # 3. Google News RSS fallback for Indian equity coverage
        try:
            q_term = f"{company_name or sym} {sym} NSE stock"
            rss_url = f"https://news.google.com/rss/search?q={quote_plus(q_term)}&hl=en-IN&gl=IN&ceid=IN:en"
            feed = feedparser.parse(rss_url)
            for entry in getattr(feed, "entries", [])[:15]:
                title = str(entry.get("title") or "").strip()
                if not title:
                    continue
                pub_dt = _parse_dt(entry.get("published"))
                src = entry.get("source")
                src_name = str(src.get("title") if isinstance(src, dict) else "Google News RSS")
                collected.append(
                    self._build_article_record(
                        symbol=sym,
                        title=title,
                        summary=str(entry.get("summary") or "")[:400],
                        source_name=src_name,
                        url=str(entry.get("link") or ""),
                        published_at=pub_dt.isoformat(),
                        retrieval_timestamp=retrieval_ts,
                    )
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Google News RSS unavailable for %s: %s", sym, exc)

        deduped = self._deduplicate_articles(collected)
        if deduped:
            self._save_articles(deduped)
        return self.summarize_articles(sym, deduped)

    def _build_article_record(
        self,
        symbol: str,
        title: str,
        summary: str,
        source_name: str,
        url: str,
        published_at: str,
        retrieval_timestamp: str,
    ) -> dict[str, Any]:
        combined = f"{title}. {summary}"
        sent = score_financial_text(combined)
        event_type, importance = classify_event(combined)
        art_hash = hashlib.sha256(f"{symbol}|{_normalize_title_key(title)}".encode("utf-8")).hexdigest()[:24]
        return {
            "article_id": art_hash,
            "symbol": symbol,
            "title": title,
            "summary": summary[:500],
            "source_name": source_name,
            "url": url,
            "published_at": published_at,
            "retrieval_timestamp": retrieval_timestamp,
            "sentiment_label": sent["label"],
            "sentiment_score": sent["score"],
            "confidence": sent["confidence"],
            "event_type": event_type,
            "importance": importance,
        }

    @staticmethod
    def _deduplicate_articles(articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for a in sorted(articles, key=lambda x: x["published_at"], reverse=True):
            key = _normalize_title_key(a["title"])
            if key and key not in seen:
                seen.add(key)
                out.append(a)
        return out

    def _save_articles(self, articles: list[dict[str, Any]]) -> None:
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO news_articles
                (article_id, symbol, title, summary, source_name, url, published_at, retrieval_timestamp,
                 sentiment_label, sentiment_score, confidence, event_type, importance)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        a["article_id"],
                        a["symbol"],
                        a["title"],
                        a["summary"],
                        a["source_name"],
                        a["url"],
                        a["published_at"],
                        a["retrieval_timestamp"],
                        a["sentiment_label"],
                        a["sentiment_score"],
                        a["confidence"],
                        a["event_type"],
                        a["importance"],
                    )
                    for a in articles
                ],
            )

    def _load_articles(self, symbol: str) -> list[dict[str, Any]]:
        if not self.sqlite_path.exists():
            return []
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM news_articles WHERE symbol = ? ORDER BY published_at DESC LIMIT 40",
                (symbol,),
            ).fetchall()
            return [dict(r) for r in rows]

    def summarize_articles(self, symbol: str, articles: list[dict[str, Any]]) -> dict[str, Any]:
        """Aggregate recent, 7-day, and 30-day sentiment metrics from real articles."""
        if not articles:
            return {
                "symbol": symbol,
                "available": False,
                "article_count": 0,
                "sentiment_score_0_100": None,
                "recent_sentiment": None,
                "sentiment_7d": None,
                "sentiment_30d": None,
                "sentiment_change_7d_vs_30d": None,
                "positive_count": 0,
                "negative_count": 0,
                "neutral_count": 0,
                "events_detected": [],
                "articles": [],
                "note": "No verified news or announcements retrieved for this symbol yet.",
            }

        now = datetime.now(timezone.utc)
        d7 = now - timedelta(days=7)
        d30 = now - timedelta(days=30)

        scores_all: list[float] = []
        scores_7d: list[float] = []
        scores_30d: list[float] = []
        pos_cnt = neg_cnt = neu_cnt = 0
        events: dict[str, int] = {}

        for a in articles:
            sc = float(a["sentiment_score"])
            scores_all.append(sc)
            pub = _parse_dt(a["published_at"])
            if pub >= d7:
                scores_7d.append(sc)
            if pub >= d30:
                scores_30d.append(sc)
            lbl = a["sentiment_label"]
            if lbl == "positive":
                pos_cnt += 1
            elif lbl == "negative":
                neg_cnt += 1
            else:
                neu_cnt += 1
            ev = a["event_type"]
            events[ev] = events.get(ev, 0) + 1

        recent_avg = sum(scores_all[:5]) / len(scores_all[:5])
        s7 = sum(scores_7d) / len(scores_7d) if scores_7d else None
        s30 = sum(scores_30d) / len(scores_30d) if scores_30d else None
        change = (s7 - s30) if (s7 is not None and s30 is not None) else None

        # Map [-1, 1] -> [0, 100]
        composite = s7 if s7 is not None else recent_avg
        score_100 = round(float(max(5.0, min(95.0, 50.0 + composite * 45.0))), 2)

        return {
            "symbol": symbol,
            "available": True,
            "article_count": len(articles),
            "sentiment_score_0_100": score_100,
            "recent_sentiment": round(recent_avg, 4),
            "sentiment_7d": round(s7, 4) if s7 is not None else None,
            "sentiment_30d": round(s30, 4) if s30 is not None else None,
            "sentiment_change_7d_vs_30d": round(change, 4) if change is not None else None,
            "positive_count": pos_cnt,
            "negative_count": neg_cnt,
            "neutral_count": neu_cnt,
            "events_detected": sorted(
                [{"event_type": k, "count": v} for k, v in events.items()],
                key=lambda x: x["count"],
                reverse=True,
            ),
            "articles": articles[:25],
            "note": "Sentiment reflects news/announcement tone only; never treat sentiment alone as a trade signal.",
        }
