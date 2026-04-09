"""
Layer 1 — Sentiment Agent

NLP analysis of recent news and earnings transcripts for the ticker.

LLM: claude-haiku-4-5-20251001 (direct Anthropic call).

Approach:
  1. Fetch last 5 days of company news (up to 15 articles)
  2. Fetch latest earnings transcript summary from EDGAR (if available)
  3. Single LLM call scores overall sentiment and extracts key themes

Output:
  {
    "signal":           "bullish" | "bearish" | "neutral"
    "confidence":       int 0-100
    "key_observations": list[str]  (top headlines / themes)
    "data": {
      "sentiment_score":  float  (-1.0 to +1.0)
      "news_count":       int
      "has_transcript":   bool
      "top_themes":       list[str]
    }
  }
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta
from typing import Optional

from src.tools.api import get_company_news
from src.tools.edgar import get_earnings_transcript

logger = logging.getLogger(__name__)

_LLM_MODEL = "claude-haiku-4-5-20251001"
_MAX_NEWS = 15


async def run(state: dict) -> dict:
    ticker = state.get("ticker", "")
    end_date = state.get("current_date", datetime.now().strftime("%Y-%m-%d"))
    api_keys = state.get("api_keys") or {}
    fin_key = api_keys.get("FINANCIAL_DATASETS_API_KEY") or os.environ.get("FINANCIAL_DATASETS_API_KEY", "")
    anthropic_key = api_keys.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY", "")

    report = _run_sentiment(ticker, end_date, fin_key, anthropic_key)
    return {"swarm_reports": {"sentiment": report}}


def _run_sentiment(ticker: str, end_date: str, fin_key: str, anthropic_key: str) -> dict:
    try:
        start_date = (datetime.strptime(end_date, "%Y-%m-%d") - timedelta(days=5)).strftime("%Y-%m-%d")

        # ── News ──────────────────────────────────────────────────────────────
        news_items = get_company_news(ticker, end_date, start_date=start_date, limit=_MAX_NEWS, api_key=fin_key) or []
        news_texts = []
        for n in news_items[:_MAX_NEWS]:
            if hasattr(n, "title"):
                headline = getattr(n, "title", "")
                snippet = getattr(n, "text", "") or getattr(n, "summary", "")
                news_texts.append(f"• {headline}: {snippet[:200]}")
            elif isinstance(n, dict):
                headline = n.get("title", "")
                snippet = n.get("text", "") or n.get("summary", "")
                news_texts.append(f"• {headline}: {snippet[:200]}")

        # ── Earnings transcript (best-effort) ─────────────────────────────────
        transcript_summary = ""
        has_transcript = False
        try:
            transcript = get_earnings_transcript(ticker, end_date, analyze_with_llm=False)
            if transcript and transcript.get("filing_url"):
                has_transcript = True
                transcript_summary = transcript.get("excerpt", "")[:500]
        except Exception:
            pass

        # ── LLM sentiment scoring ─────────────────────────────────────────────
        if not news_texts and not transcript_summary:
            return {
                "signal": "neutral",
                "confidence": 20,
                "key_observations": ["No recent news available"],
                "data": {"sentiment_score": 0.0, "news_count": 0, "has_transcript": False, "top_themes": []},
            }

        news_block = "\n".join(news_texts) if news_texts else "No recent news."
        transcript_block = f"\nEarnings transcript excerpt:\n{transcript_summary}" if transcript_summary else ""

        prompt = f"""Analyze the sentiment for {ticker} based on recent news and earnings.

NEWS (last 5 days):
{news_block}
{transcript_block}

Respond in JSON only:
{{
  "signal": "bullish"|"bearish"|"neutral",
  "confidence": 0-100,
  "sentiment_score": -1.0 to 1.0,
  "top_themes": ["theme1", "theme2", "theme3"],
  "key_observations": ["obs1", "obs2", "obs3"]
}}

Guidelines:
- confidence 70+ only if there are 5+ articles with consistent tone
- key_observations: structured facts, not paragraphs (e.g. "Revenue guidance raised +8%")
- top_themes: short labels (e.g. "supply chain risk", "AI demand", "margin compression")"""

        result = _call_llm(prompt, anthropic_key)
        if result:
            return {
                "signal": result.get("signal", "neutral"),
                "confidence": result.get("confidence", 30),
                "key_observations": result.get("key_observations", [])[:4],
                "data": {
                    "sentiment_score": result.get("sentiment_score", 0.0),
                    "news_count": len(news_texts),
                    "has_transcript": has_transcript,
                    "top_themes": result.get("top_themes", []),
                },
            }

        # Fallback: simple keyword scoring
        return _keyword_fallback(news_texts, has_transcript)

    except Exception as e:
        logger.error("Sentiment agent error: %s", e)
        return {"signal": "neutral", "confidence": 0, "key_observations": [f"Error: {e}"], "data": {}}


def _call_llm(prompt: str, api_key: str) -> Optional[dict]:
    try:
        from anthropic import Anthropic
        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            return None
        client = Anthropic(api_key=key)
        resp = client.messages.create(
            model=_LLM_MODEL,
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = resp.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1].lstrip("json").strip()
        return json.loads(raw)
    except Exception as e:
        logger.warning("Sentiment LLM call failed: %s", e)
        return None


def _keyword_fallback(news_texts: list[str], has_transcript: bool) -> dict:
    """Simple keyword-based sentiment when LLM is unavailable."""
    bull_words = {"beat", "surge", "gain", "positive", "raise", "upgrade", "strong", "growth"}
    bear_words = {"miss", "decline", "loss", "negative", "cut", "downgrade", "weak", "layoff"}
    text_lower = " ".join(news_texts).lower()
    b = sum(1 for w in bull_words if w in text_lower)
    br = sum(1 for w in bear_words if w in text_lower)
    net = b - br
    signal = "bullish" if net >= 2 else ("bearish" if net <= -2 else "neutral")
    return {
        "signal": signal,
        "confidence": 30,
        "key_observations": [f"Keyword score: {b} bullish / {br} bearish"],
        "data": {"sentiment_score": net * 0.15, "news_count": len(news_texts), "has_transcript": has_transcript, "top_themes": []},
    }
