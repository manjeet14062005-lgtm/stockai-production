"""
features/sentiment.py — Bonus NLP feature
News sentiment scoring using FinBERT / VADER.
Adds a sentiment score feature to the feature matrix.
"""

import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from utils.logger import get_run_logger
from utils.config import get_config

logger = get_run_logger("sentiment")


class SentimentAnalyzer:
    """
    Fetches financial news and computes sentiment scores.

    Backend priority:
      1. FinBERT (transformers) — most accurate
      2. VADER — lightweight fallback
      3. Rule-based keyword scoring — always available
    """

    # Positive / negative keyword lists (simplified)
    POSITIVE_WORDS = {
        "beat", "exceeded", "surged", "record", "strong", "outperform",
        "raised", "upgrade", "bullish", "growth", "profit", "gain",
    }
    NEGATIVE_WORDS = {
        "miss", "disappointed", "decline", "fell", "warning", "downgrade",
        "bearish", "loss", "layoff", "debt", "recession", "fraud",
    }

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.cfg = get_config(config_path)
        self.sent_cfg = self.cfg["sentiment"]
        self._finbert = None
        self._vader = None
        self._backend = "keyword"
        self._init_backend()

    def _init_backend(self) -> None:
        """Try to load FinBERT, fall back to VADER, then keyword."""
        try:
            from transformers import pipeline
            self._finbert = pipeline(
                "text-classification",
                model="ProsusAI/finbert",
                top_k=None,
                truncation=True,
                max_length=512,
            )
            self._backend = "finbert"
            logger.info("Sentiment backend: FinBERT")
        except ImportError:
            pass

        if self._backend == "keyword":
            try:
                from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
                self._vader = SentimentIntensityAnalyzer()
                self._backend = "vader"
                logger.info("Sentiment backend: VADER")
            except ImportError:
                logger.info("Sentiment backend: keyword rules (no transformers/vader installed)")

    def score_text(self, text: str) -> float:
        """
        Score a single text string.
        Returns: float in [-1, 1] (negative → bearish, positive → bullish)
        """
        if not text or not isinstance(text, str):
            return 0.0

        if self._backend == "finbert":
            try:
                results = self._finbert(text[:512])[0]
                score_map = {r["label"]: r["score"] for r in results}
                return float(score_map.get("positive", 0) - score_map.get("negative", 0))
            except Exception as e:
                logger.debug(f"FinBERT error: {e}")

        if self._backend == "vader":
            scores = self._vader.polarity_scores(text)
            return float(scores["compound"])

        # Keyword fallback
        words = set(text.lower().split())
        pos = len(words & self.POSITIVE_WORDS)
        neg = len(words & self.NEGATIVE_WORDS)
        total = pos + neg
        if total == 0:
            return 0.0
        return float((pos - neg) / total)

    def score_headlines(self, headlines: List[str]) -> float:
        """Average sentiment over a list of headlines."""
        if not headlines:
            return 0.0
        scores = [self.score_text(h) for h in headlines]
        return float(np.mean(scores))

    def fetch_news_sentiment(self, ticker: str, days: int = 7) -> Dict:
        """
        Fetch recent news and return sentiment summary.

        Args:
            ticker: Stock ticker
            days: Look-back window in days

        Returns:
            {score, n_articles, positive_count, negative_count, neutral_count}
        """
        api_key = self.sent_cfg.get("news_api_key", "")
        headlines = []

        if api_key:
            headlines = self._fetch_from_newsapi(ticker, days, api_key)

        if not headlines:
            # Fall back to Yahoo Finance RSS (no key required)
            headlines = self._fetch_from_yahoo_rss(ticker)

        if not headlines:
            logger.debug(f"[{ticker}] No news found")
            return {"score": 0.0, "n_articles": 0}

        scores = [self.score_text(h) for h in headlines]
        pos = sum(1 for s in scores if s > 0.1)
        neg = sum(1 for s in scores if s < -0.1)
        neu = len(scores) - pos - neg

        return {
            "score": round(float(np.mean(scores)), 4),
            "n_articles": len(headlines),
            "positive_count": pos,
            "negative_count": neg,
            "neutral_count": neu,
            "backend": self._backend,
        }

    def add_sentiment_feature(
        self, df: pd.DataFrame, ticker: str
    ) -> pd.DataFrame:
        """
        Add rolling sentiment score as a feature column to the DataFrame.
        Uses a static score for today applied to the last N rows.
        (For production: integrate with a daily news sentiment pipeline.)
        """
        if not self.sent_cfg.get("enabled", False):
            df["sentiment_score"] = 0.0
            return df

        sent = self.fetch_news_sentiment(ticker, days=self.sent_cfg.get("lookback_days", 7))
        score = sent.get("score", 0.0)
        # Apply today's sentiment to last 5 rows; default 0 for historical
        df["sentiment_score"] = 0.0
        df.iloc[-5:, df.columns.get_loc("sentiment_score")] = score
        logger.info(f"[{ticker}] Sentiment score: {score:.3f} ({sent.get('n_articles', 0)} articles)")
        return df

    # ------------------------------------------------------------------ #

    def _fetch_from_newsapi(self, ticker: str, days: int, api_key: str) -> List[str]:
        try:
            import requests
            from_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
            url = "https://newsapi.org/v2/everything"
            params = {
                "q": ticker,
                "from": from_date,
                "sortBy": "relevancy",
                "language": "en",
                "pageSize": 30,
                "apiKey": api_key,
            }
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            articles = resp.json().get("articles", [])
            return [
                a.get("title", "") + " " + a.get("description", "")
                for a in articles
                if a.get("title")
            ]
        except Exception as e:
            logger.debug(f"NewsAPI error: {e}")
            return []

    def _fetch_from_yahoo_rss(self, ticker: str) -> List[str]:
        """Fetch news from Yahoo Finance RSS feed (no API key needed)."""
        try:
            import requests
            url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
            resp = requests.get(url, timeout=10)
            if resp.status_code != 200:
                return []
            import re
            titles = re.findall(r"<title>(.*?)</title>", resp.text)
            return [t for t in titles if ticker.upper() not in t and "Yahoo" not in t][:20]
        except Exception as e:
            logger.debug(f"Yahoo RSS error: {e}")
            return []
