"""News, corporate announcements, sentiment, and event intelligence engine."""

from src.sentiment_engine.analyzer import (
    NewsSentimentEngine,
    classify_event,
    score_financial_text,
)

__all__ = ["NewsSentimentEngine", "classify_event", "score_financial_text"]
