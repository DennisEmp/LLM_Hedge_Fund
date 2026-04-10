"""Layer 1 — Social Sentiment Agent (7th agent) — Gap 5D.

Wraps SocialSentimentEngine from Gap 4A and formats the result
as a standard swarm report dict for Layer 1 consensus.

Output schema (same as all other L1 agents):
  {
    "signal":           "bullish" | "bearish" | "neutral"
    "confidence":       int 0-100
    "key_observations": list[str]
    "data": {
      "reddit_score":   float,
      "x_score":        float,
      "weighted_score": float,
      "post_count":     int,
      "source_breakdown": dict,
    }
  }
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


async def run(state: dict) -> dict:
    ticker = state.get("ticker", "")
    report = _run_social_sentiment(ticker)
    return {"swarm_reports": {"social_sentiment": report}}


def _run_social_sentiment(ticker: str) -> dict:
    try:
        from src.data.alternative.social_sentiment import SocialSentimentEngine

        engine = SocialSentimentEngine()
        swarm_report = engine.to_swarm_report(ticker)

        # Reformat into standard L1 schema
        data = swarm_report.get("data", {})
        signal = swarm_report.get("signal", "neutral")
        confidence = swarm_report.get("confidence", 0)
        observations = swarm_report.get("key_observations", [])

        return {
            "signal": signal,
            "confidence": confidence,
            "key_observations": observations[:4],
            "data": {
                "reddit_score": data.get("reddit_score", 0.0),
                "x_score": data.get("x_score", 0.0),
                "weighted_score": data.get("weighted_score", 0.0),
                "post_count": data.get("post_count", 0),
                "source_breakdown": data.get("source_breakdown", {}),
            },
        }
    except ImportError:
        logger.warning("social_sentiment module not available — neutral stub returned")
        return _neutral_stub("social_sentiment_unavailable")
    except Exception as exc:
        logger.error("Social sentiment agent error for %s: %s", ticker, exc)
        return _neutral_stub(str(exc))


def _neutral_stub(reason: str) -> dict:
    return {
        "signal": "neutral",
        "confidence": 0,
        "key_observations": [f"Social sentiment unavailable: {reason}"],
        "data": {},
    }
