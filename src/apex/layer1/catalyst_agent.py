"""
Layer 1 — Catalyst Agent

Identifies near-term binary catalysts that could move the stock:
  - Recent earnings surprise (reported EPS vs consensus)
  - Post-Earnings Announcement Drift (PEAD) signal
  - Insider Form 4 activity from EDGAR (last 30 days)
  - M&A / major corporate action from recent news (LLM-parsed)

LLM: claude-haiku-4-5-20251001 — used only for M&A/catalyst news parsing.
     Direct Anthropic call (no LangChain overhead).

Output:
  {
    "signal":           "bullish" | "bearish" | "neutral"
    "confidence":       int 0-100
    "key_observations": list[str]
    "data": {
      "earnings_surprise_pct": float | None
      "pead_signal":           "bullish" | "bearish" | "neutral" | None
      "insider_net_shares":    int    (positive = net buying)
      "insider_sentiment":     "bullish" | "bearish" | "neutral"
      "has_catalyst_news":     bool
      "catalyst_type":         str | None  ("earnings" | "ma" | "spin_off" | "fda" | "guidance" | "none")
    }
  }
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta
from typing import Optional

from src.tools.api import get_financial_metrics, get_company_news
from src.tools.edgar import get_insider_trades_edgar

logger = logging.getLogger(__name__)

_LLM_MODEL = "claude-haiku-4-5-20251001"
_MAX_NEWS = 10


# ─── Earnings surprise ────────────────────────────────────────────────────────

def _earnings_surprise(ticker: str, end_date: str, api_key: str) -> Optional[float]:
    """
    Returns the most recent earnings surprise as a percentage.
    Positive = beat, negative = miss. None if unavailable.
    """
    try:
        metrics = get_financial_metrics(ticker, end_date, limit=2, api_key=api_key)
        if not metrics:
            return None
        m = metrics[0]
        eps_reported = getattr(m, "earnings_per_share", None)
        eps_estimate = getattr(m, "analyst_estimates", None)
        if eps_reported is not None and eps_estimate and eps_estimate != 0:
            surprise = (eps_reported - eps_estimate) / abs(eps_estimate) * 100
            return round(surprise, 2)
    except Exception:
        pass
    return None


def _pead_signal(surprise_pct: Optional[float]) -> str:
    """Post-Earnings Announcement Drift: stocks that beat tend to keep drifting up."""
    if surprise_pct is None:
        return "neutral"
    if surprise_pct > 5:
        return "bullish"
    if surprise_pct < -5:
        return "bearish"
    return "neutral"


# ─── Insider trades ───────────────────────────────────────────────────────────

def _insider_sentiment(ticker: str, end_date: str) -> tuple[int, str]:
    """
    Returns (net_shares_bought, sentiment_label).
    net_shares > 0 = net buying (bullish), < 0 = net selling (bearish).
    """
    try:
        trades = get_insider_trades_edgar(ticker, end_date, lookback_days=30)
        if not trades or not isinstance(trades, list):
            return 0, "neutral"

        net_shares = 0
        for t in trades:
            shares = t.get("shares", 0) or 0
            tx_type = t.get("transaction_type", "").lower()
            if "purchase" in tx_type or "buy" in tx_type:
                net_shares += shares
            elif "sale" in tx_type or "sell" in tx_type:
                net_shares -= shares

        if net_shares > 5000:
            return net_shares, "bullish"
        if net_shares < -10000:
            return net_shares, "bearish"
        return net_shares, "neutral"
    except Exception as e:
        logger.debug("Insider trade fetch failed for %s: %s", ticker, e)
        return 0, "neutral"


# ─── News / catalyst LLM parsing ─────────────────────────────────────────────

def _parse_catalyst_news(ticker: str, news_items: list, api_key: str) -> dict:
    """
    Use Claude Haiku to scan recent news for binary catalysts.
    Returns {"has_catalyst": bool, "catalyst_type": str, "summary": str, "signal": str}
    """
    if not news_items:
        return {"has_catalyst": False, "catalyst_type": "none", "summary": "", "signal": "neutral"}

    headlines = "\n".join(
        f"- {n.get('title', '')} ({n.get('date', '')})"
        for n in news_items[:_MAX_NEWS]
        if n.get("title")
    )

    prompt = f"""Analyze these recent news headlines for {ticker}.
Identify if there is a near-term binary catalyst (M&A, FDA decision, spin-off, guidance change, earnings).

Headlines:
{headlines}

Respond in JSON only:
{{
  "has_catalyst": true/false,
  "catalyst_type": "earnings"|"ma"|"spin_off"|"fda"|"guidance"|"none",
  "signal": "bullish"|"bearish"|"neutral",
  "summary": "one sentence"
}}"""

    try:
        from anthropic import Anthropic
        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            return {"has_catalyst": False, "catalyst_type": "none", "summary": "", "signal": "neutral"}

        client = Anthropic(api_key=key)
        resp = client.messages.create(
            model=_LLM_MODEL,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = resp.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1].lstrip("json").strip()
        return json.loads(raw)
    except Exception as e:
        logger.debug("Catalyst LLM call failed: %s", e)
        return {"has_catalyst": False, "catalyst_type": "none", "summary": "", "signal": "neutral"}


# ─── Main ─────────────────────────────────────────────────────────────────────

async def run(state: dict) -> dict:
    ticker = state.get("ticker", "")
    end_date = state.get("current_date", datetime.now().strftime("%Y-%m-%d"))
    api_keys = state.get("api_keys") or {}
    fin_api_key = api_keys.get("FINANCIAL_DATASETS_API_KEY") or os.environ.get("FINANCIAL_DATASETS_API_KEY", "")
    anthropic_key = api_keys.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY", "")

    report = _run_catalyst(ticker, end_date, fin_api_key, anthropic_key)
    return {"swarm_reports": {"catalyst": report}}


def _run_catalyst(ticker: str, end_date: str, fin_api_key: str, anthropic_key: str) -> dict:
    try:
        # Earnings
        surprise = _earnings_surprise(ticker, end_date, fin_api_key)
        pead = _pead_signal(surprise)

        # Insiders
        net_shares, insider_sent = _insider_sentiment(ticker, end_date)

        # News catalyst
        start_news = (datetime.strptime(end_date, "%Y-%m-%d") - timedelta(days=14)).strftime("%Y-%m-%d")
        news = get_company_news(ticker, end_date, start_date=start_news, limit=_MAX_NEWS, api_key=fin_api_key) or []
        catalyst = _parse_catalyst_news(ticker, [n.__dict__ if hasattr(n, '__dict__') else n for n in news], anthropic_key)

        # ── Signal aggregation ────────────────────────────────────────────────
        scores = {"bullish": 0, "bearish": 0}
        observations = []

        if pead == "bullish":
            scores["bullish"] += 2
            observations.append(f"Earnings beat: +{surprise:.1f}% surprise → PEAD bullish")
        elif pead == "bearish":
            scores["bearish"] += 2
            observations.append(f"Earnings miss: {surprise:.1f}% surprise → PEAD bearish")

        if insider_sent == "bullish":
            scores["bullish"] += 2
            observations.append(f"Insider net buying: +{net_shares:,} shares")
        elif insider_sent == "bearish":
            scores["bearish"] += 1
            observations.append(f"Insider net selling: {net_shares:,} shares")

        cat_signal = catalyst.get("signal", "neutral")
        if cat_signal == "bullish":
            scores["bullish"] += 2
            observations.append(f"Catalyst ({catalyst.get('catalyst_type')}): {catalyst.get('summary', '')}")
        elif cat_signal == "bearish":
            scores["bearish"] += 2
            observations.append(f"Negative catalyst ({catalyst.get('catalyst_type')}): {catalyst.get('summary', '')}")

        net = scores["bullish"] - scores["bearish"]
        if net >= 2:
            signal, confidence = "bullish", min(50 + net * 12, 88)
        elif net <= -2:
            signal, confidence = "bearish", min(50 + abs(net) * 12, 88)
        else:
            signal, confidence = "neutral", 35

        return {
            "signal": signal,
            "confidence": confidence,
            "key_observations": observations[:4],
            "data": {
                "earnings_surprise_pct": surprise,
                "pead_signal": pead,
                "insider_net_shares": net_shares,
                "insider_sentiment": insider_sent,
                "has_catalyst_news": catalyst.get("has_catalyst", False),
                "catalyst_type": catalyst.get("catalyst_type", "none"),
            },
        }

    except Exception as e:
        logger.error("Catalyst agent error: %s", e)
        return {"signal": "neutral", "confidence": 0, "key_observations": [f"Error: {e}"], "data": {}}
