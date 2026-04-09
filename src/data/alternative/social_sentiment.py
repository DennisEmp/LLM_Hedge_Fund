"""Reddit & X (Twitter) Sentiment Engine — Gap 4A.

Uses FinBERT (ProsusAI/finbert) for fast NLP sentiment on retail social media.
No LLM calls — pure transformer inference on CPU, target < 2s per 100 comments.

Architecture:
  RedditCollector    → raw posts/comments via praw
  XCollector         → recent tweets via X API v2
  FinBERTClassifier  → batch sentiment scoring (50 texts at a time)
  SocialSentimentAggregator → combines with temporal decay + configurable weights
  SocialSentimentEngine → top-level façade
"""
from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_REDDIT_SUBREDDITS = [
    "wallstreetbets", "stocks", "investing",
    "SecurityAnalysis", "options", "StockMarket",
]
_REDDIT_LOOKBACK_MIN   = 60
_X_LOOKBACK_MIN        = 60
_X_MIN_FOLLOWERS       = 1000
_X_INFLUENCER_THRESH   = 100_000
_DECAY_LAMBDA          = 0.05     # exp decay per minute
_CACHE_TTL_SEC         = 300      # 5-minute in-memory cache
_FINBERT_BATCH         = 50
_FINBERT_MODEL         = "ProsusAI/finbert"

_REDDIT_WEIGHT         = 0.40
_X_WEIGHT              = 0.60


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class RedditSentiment:
    ticker: str
    score_weighted: float           # -1 … +1
    mention_count: int
    viral_score: float              # awards + high-upvote posts
    comment_velocity: float         # comments per minute in window
    subreddit_breakdown: dict       # {subreddit: score}
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class XSentiment:
    ticker: str
    score_weighted: float
    tweet_count: int
    influencer_score: float         # weighted score from influencer accounts
    retweet_velocity: float
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class SocialCompositeSignal:
    ticker: str
    social_composite_score: float   # -1 … +1
    reddit_score: float
    x_score: float
    mention_count: int
    influencer_score: float
    viral_score: float
    signal: str                      # "bullish" | "bearish" | "neutral"
    confidence: int                  # 0-100
    reasoning: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# FinBERT Classifier (lazy singleton)
# ---------------------------------------------------------------------------

class FinBERTClassifier:
    """Lazy-loaded FinBERT pipeline. Singleton per process."""

    _instance: Optional["FinBERTClassifier"] = None
    _pipeline = None

    @classmethod
    def get(cls) -> "FinBERTClassifier":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def load(self) -> bool:
        if self._pipeline is not None:
            return True
        try:
            from transformers import pipeline
            self._pipeline = pipeline(
                "text-classification",
                model=_FINBERT_MODEL,
                device=-1,          # CPU; set device=0 for GPU if available
                top_k=None,         # return all labels
                truncation=True,
                max_length=512,
            )
            logger.info("FinBERT loaded successfully")
            return True
        except Exception as exc:
            logger.warning("FinBERT unavailable: %s — using lexicon fallback", exc)
            return False

    def score_batch(self, texts: list[str]) -> list[float]:
        """Return list of sentiment scores in [-1, +1].

        Falls back to simple lexicon if FinBERT not available.
        """
        if not texts:
            return []
        if self._pipeline is None:
            self.load()

        if self._pipeline is not None:
            try:
                results = []
                for i in range(0, len(texts), _FINBERT_BATCH):
                    batch = texts[i:i + _FINBERT_BATCH]
                    preds = self._pipeline(batch)
                    for item_preds in preds:
                        scores = {p["label"]: p["score"] for p in item_preds}
                        pos = scores.get("positive", 0.0)
                        neg = scores.get("negative", 0.0)
                        # Range: +1 (fully positive) to -1 (fully negative)
                        results.append(pos - neg)
                return results
            except Exception as exc:
                logger.warning("FinBERT inference failed: %s — using lexicon", exc)

        # Lexicon fallback
        return [self._lexicon_score(t) for t in texts]

    @staticmethod
    def _lexicon_score(text: str) -> float:
        text_lower = text.lower()
        positive_words = ["bullish", "buy", "long", "moon", "🚀", "calls", "breakout",
                          "strong", "rally", "gain", "profit", "squeeze", "up"]
        negative_words = ["bearish", "sell", "short", "dump", "puts", "crash",
                          "drop", "loss", "weak", "down", "decline", "fear"]
        pos = sum(1 for w in positive_words if w in text_lower)
        neg = sum(1 for w in negative_words if w in text_lower)
        total = pos + neg
        if total == 0:
            return 0.0
        return (pos - neg) / total


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def _preprocess(text: str) -> str:
    """Remove tickers, URLs, normalize for FinBERT."""
    import re
    text = re.sub(r"\$[A-Z]{1,5}", "", text)   # remove $AAPL
    text = re.sub(r"#[A-Z]{1,5}\b", "", text)  # remove #AAPL
    text = re.sub(r"http\S+", "", text)         # remove URLs
    text = re.sub(r"[^\w\s.,!?'-]", " ", text) # remove emojis / special chars
    return text.strip()[:400]                   # cap at 400 chars


# ---------------------------------------------------------------------------
# Temporal decay weight
# ---------------------------------------------------------------------------

def _temporal_weight(created_utc: datetime, now: datetime, lam: float = _DECAY_LAMBDA) -> float:
    minutes_ago = (now - created_utc).total_seconds() / 60.0
    return math.exp(-lam * max(minutes_ago, 0.0))


# ---------------------------------------------------------------------------
# Reddit Collector
# ---------------------------------------------------------------------------

class RedditCollector:
    """Fetches recent ticker mentions from Reddit via praw."""

    def __init__(self) -> None:
        self._reddit = None

    def _get_client(self):
        if self._reddit is not None:
            return self._reddit
        try:
            import praw
            client_id = os.environ.get("REDDIT_CLIENT_ID", "")
            client_secret = os.environ.get("REDDIT_CLIENT_SECRET", "")
            user_agent = os.environ.get("REDDIT_USER_AGENT", "ai-hedge-fund/1.0")
            if not client_id or not client_secret:
                return None
            self._reddit = praw.Reddit(
                client_id=client_id,
                client_secret=client_secret,
                user_agent=user_agent,
            )
            return self._reddit
        except ImportError:
            logger.debug("praw not installed — Reddit collector disabled")
            return None
        except Exception as exc:
            logger.warning("Reddit client init failed: %s", exc)
            return None

    def collect(self, ticker: str, lookback_min: int = _REDDIT_LOOKBACK_MIN) -> list[dict]:
        """Return list of {text, created_utc, upvote_ratio, awards, subreddit}."""
        reddit = self._get_client()
        if reddit is None:
            return []

        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(minutes=lookback_min)
        items = []

        for sub_name in _REDDIT_SUBREDDITS:
            try:
                subreddit = reddit.subreddit(sub_name)
                for post in subreddit.search(
                    f"${ticker} OR {ticker}", sort="new", time_filter="hour", limit=20
                ):
                    created = datetime.fromtimestamp(post.created_utc, tz=timezone.utc)
                    if created < cutoff:
                        continue
                    items.append({
                        "text": f"{post.title} {post.selftext[:200]}",
                        "created_utc": created,
                        "upvote_ratio": post.upvote_ratio or 0.5,
                        "awards": post.total_awards_received or 0,
                        "subreddit": sub_name,
                        "comments": post.num_comments,
                    })
                    # Top 3 comments
                    try:
                        post.comments.replace_more(limit=0)
                        for c in list(post.comments)[:3]:
                            c_dt = datetime.fromtimestamp(c.created_utc, tz=timezone.utc)
                            if c_dt >= cutoff:
                                items.append({
                                    "text": c.body[:300],
                                    "created_utc": c_dt,
                                    "upvote_ratio": 0.5,
                                    "awards": 0,
                                    "subreddit": sub_name,
                                    "comments": 0,
                                })
                    except Exception:
                        pass
            except Exception as exc:
                logger.debug("Reddit sub %s failed: %s", sub_name, exc)
        return items


# ---------------------------------------------------------------------------
# X (Twitter) Collector
# ---------------------------------------------------------------------------

class XCollector:
    """Fetches recent ticker tweets via X API v2."""

    def collect(self, ticker: str, lookback_min: int = _X_LOOKBACK_MIN) -> list[dict]:
        bearer = os.environ.get("X_BEARER_TOKEN", "")
        if not bearer:
            return []
        try:
            import requests
            now = datetime.now(timezone.utc)
            start_time = (now - timedelta(minutes=lookback_min)).strftime("%Y-%m-%dT%H:%M:%SZ")
            query = f"(${ticker} OR #{ticker}) lang:en -is:retweet"
            url = "https://api.twitter.com/2/tweets/search/recent"
            headers = {"Authorization": f"Bearer {bearer}"}
            params = {
                "query": query,
                "start_time": start_time,
                "max_results": 100,
                "tweet.fields": "created_at,public_metrics",
                "expansions": "author_id",
                "user.fields": "public_metrics,verified",
            }
            resp = requests.get(url, headers=headers, params=params, timeout=10)
            if resp.status_code != 200:
                logger.debug("X API error %d: %s", resp.status_code, resp.text[:200])
                return []
            data = resp.json()
            tweets = data.get("data", [])
            users_by_id = {
                u["id"]: u
                for u in data.get("includes", {}).get("users", [])
            }
            items = []
            for t in tweets:
                author_id = t.get("author_id", "")
                user = users_by_id.get(author_id, {})
                followers = user.get("public_metrics", {}).get("followers_count", 0)
                if followers < _X_MIN_FOLLOWERS and not user.get("verified", False):
                    continue
                created = datetime.fromisoformat(
                    t.get("created_at", now.isoformat()).replace("Z", "+00:00")
                )
                metrics = t.get("public_metrics", {})
                items.append({
                    "text": t.get("text", ""),
                    "created_utc": created,
                    "followers": followers,
                    "retweet_count": metrics.get("retweet_count", 0),
                    "like_count": metrics.get("like_count", 0),
                    "is_influencer": followers >= _X_INFLUENCER_THRESH,
                })
            return items
        except Exception as exc:
            logger.warning("X collector failed for %s: %s", ticker, exc)
            return []


# ---------------------------------------------------------------------------
# SocialSentimentAggregator
# ---------------------------------------------------------------------------

class SocialSentimentAggregator:
    """Combines Reddit + X signals with temporal decay and configurable weights."""

    def __init__(
        self,
        reddit_weight: float = _REDDIT_WEIGHT,
        x_weight: float = _X_WEIGHT,
        db=None,
    ) -> None:
        self._rw = reddit_weight
        self._xw = x_weight
        self._db = db
        self._reddit = RedditCollector()
        self._x = XCollector()
        self._finbert = FinBERTClassifier.get()
        self._finbert.load()
        # Cache: ticker → (composite_signal, expires_at)
        self._cache: dict[str, tuple[SocialCompositeSignal, float]] = {}

    def get(self, ticker: str) -> SocialCompositeSignal:
        """Return cached or freshly computed composite signal."""
        now_ts = time.time()
        if ticker in self._cache:
            cached_sig, expires = self._cache[ticker]
            if now_ts < expires:
                return cached_sig
        sig = self._compute(ticker)
        self._cache[ticker] = (sig, now_ts + _CACHE_TTL_SEC)
        self._persist(sig)
        return sig

    def _compute(self, ticker: str) -> SocialCompositeSignal:
        now = datetime.now(timezone.utc)

        # ── Reddit ────────────────────────────────────────────────────────────
        reddit_items = self._reddit.collect(ticker)
        reddit_score = 0.0
        viral_score = 0.0
        comment_velocity = 0.0
        subreddit_breakdown: dict[str, list[float]] = {}

        if reddit_items:
            texts = [_preprocess(i["text"]) for i in reddit_items]
            sentiments = self._finbert.score_batch(texts)
            total_w = 0.0
            for item, sent in zip(reddit_items, sentiments):
                w = _temporal_weight(item["created_utc"], now) * (
                    0.5 + 0.5 * item.get("upvote_ratio", 0.5)
                )
                reddit_score += sent * w
                total_w += w
                viral_score += item.get("awards", 0) * 0.1
                comment_velocity += item.get("comments", 0)
                sub = item.get("subreddit", "unknown")
                subreddit_breakdown.setdefault(sub, []).append(sent)

            if total_w > 0:
                reddit_score /= total_w
            comment_velocity /= max(1, _REDDIT_LOOKBACK_MIN)

        # Subreddit mean scores
        sub_means = {k: sum(v) / len(v) for k, v in subreddit_breakdown.items()}

        # ── X ─────────────────────────────────────────────────────────────────
        x_items = self._x.collect(ticker)
        x_score = 0.0
        influencer_score = 0.0
        retweet_velocity = 0.0

        if x_items:
            texts = [_preprocess(i["text"]) for i in x_items]
            sentiments = self._finbert.score_batch(texts)
            total_w = 0.0
            influencer_w = 0.0
            for item, sent in zip(x_items, sentiments):
                # Follower log-weight
                follower_scale = math.log10(max(item.get("followers", 1000), 10)) / 6
                w = _temporal_weight(item["created_utc"], now) * follower_scale
                x_score += sent * w
                total_w += w
                if item.get("is_influencer", False):
                    influencer_score += sent * follower_scale
                    influencer_w += follower_scale
                retweet_velocity += item.get("retweet_count", 0)

            if total_w > 0:
                x_score /= total_w
            if influencer_w > 0:
                influencer_score /= influencer_w
            retweet_velocity /= max(1, _X_LOOKBACK_MIN)

        # ── Composite ─────────────────────────────────────────────────────────
        has_reddit = len(reddit_items) > 0
        has_x = len(x_items) > 0

        if has_reddit and has_x:
            composite = (self._rw * reddit_score + self._xw * x_score) / (self._rw + self._xw)
        elif has_reddit:
            composite = reddit_score
        elif has_x:
            composite = x_score
        else:
            composite = 0.0

        # Signal + confidence
        if composite >= 0.20:
            signal = "bullish"
            confidence = min(95, int(50 + composite * 150))
        elif composite <= -0.20:
            signal = "bearish"
            confidence = min(95, int(50 + abs(composite) * 150))
        else:
            signal = "neutral"
            confidence = max(20, int(30 - abs(composite) * 50))

        # Reduce confidence when data is sparse
        total_mentions = len(reddit_items) + len(x_items)
        if total_mentions < 5:
            confidence = min(confidence, 30)

        reasoning = (
            f"Reddit {reddit_score:+.2f} ({len(reddit_items)} items, "
            f"viral={viral_score:.1f}), "
            f"X {x_score:+.2f} ({len(x_items)} tweets, "
            f"influencer={influencer_score:+.2f})"
        )

        return SocialCompositeSignal(
            ticker=ticker,
            social_composite_score=round(composite, 4),
            reddit_score=round(reddit_score, 4),
            x_score=round(x_score, 4),
            mention_count=total_mentions,
            influencer_score=round(influencer_score, 4),
            viral_score=round(viral_score, 2),
            signal=signal,
            confidence=confidence,
            reasoning=reasoning,
        )

    def _persist(self, sig: SocialCompositeSignal) -> None:
        if self._db is None:
            return
        try:
            from app.backend.database.models import SocialSentimentRecord
            row = SocialSentimentRecord(
                ticker=sig.ticker,
                social_composite_score=sig.social_composite_score,
                reddit_score=sig.reddit_score,
                x_score=sig.x_score,
                mention_count=sig.mention_count,
                influencer_score=sig.influencer_score,
                viral_score=sig.viral_score,
                signal=sig.signal,
                confidence=sig.confidence,
            )
            self._db.add(row)
            self._db.commit()
        except Exception as exc:
            logger.debug("SocialSentiment persist failed: %s", exc)
            if self._db:
                try:
                    self._db.rollback()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Top-level façade
# ---------------------------------------------------------------------------

class SocialSentimentEngine:
    """Public interface for social sentiment signals."""

    def __init__(self, db=None) -> None:
        self._agg = SocialSentimentAggregator(db=db)

    def get_signal(self, ticker: str) -> SocialCompositeSignal:
        return self._agg.get(ticker)

    def to_swarm_report(self, ticker: str) -> dict:
        """Format signal for APEX L1 swarm output."""
        sig = self.get_signal(ticker)
        return {
            "signal": sig.signal,
            "confidence": sig.confidence,
            "key_observations": [
                sig.reasoning,
                f"Composite score: {sig.social_composite_score:+.3f}",
                f"Total mentions: {sig.mention_count}",
            ],
            "data": {
                "social_composite_score": sig.social_composite_score,
                "reddit_score": sig.reddit_score,
                "x_score": sig.x_score,
                "mention_count": sig.mention_count,
                "influencer_score": sig.influencer_score,
                "viral_score": sig.viral_score,
            },
        }
