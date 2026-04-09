"""
EDGAR Analyst Agent.

Fetches and analyzes:
  1. Earnings call transcripts / 8-K/10-Q filings from SEC EDGAR.
  2. Dark pool activity (Unusual Whales → Polygon TRF fallback).
  3. Insider trading signals from Form 4 (supplements get_insider_trades()).

Always processed by the Fundamental Analyst domain for memory injection purposes.
"""
from __future__ import annotations

import json
import logging
from typing import Optional

from langchain_core.messages import HumanMessage

from src.graph.state import AgentState, show_agent_reasoning
from src.utils.progress import progress
from src.utils.api_key import get_api_key_from_state
from src.tools.edgar import get_earnings_transcript
from src.tools.dark_pool import get_dark_pool_activity

logger = logging.getLogger(__name__)


def edgar_analyst_agent(state: AgentState, agent_id: str = "edgar_analyst_agent"):
    """
    Fetches EDGAR filings, transcript analysis, and dark pool data.
    Generates a signal per ticker and stores it in analyst_signals.
    """
    data = state["data"]
    end_date = data["end_date"]
    tickers = data["tickers"]

    # Get Anthropic key for transcript analysis (Claude Haiku)
    anthropic_key: Optional[str] = None
    request = state.get("metadata", {}).get("request")
    if request and hasattr(request, "api_keys") and request.api_keys:
        anthropic_key = request.api_keys.get("ANTHROPIC_API_KEY")

    edgar_analysis: dict[str, dict] = {}

    for ticker in tickers:
        progress.update_status(agent_id, ticker, "Fetching EDGAR filings")

        # ── 1. Earnings transcript ─────────────────────────────────────────
        transcript_result = None
        transcript_signal = "neutral"
        transcript_confidence = 30
        try:
            transcript_result = get_earnings_transcript(
                ticker=ticker,
                end_date=end_date,
                lookback_days=90,
                analyze_with_llm=bool(anthropic_key),
                anthropic_api_key=anthropic_key,
            )
            if transcript_result and transcript_result.structured_analysis:
                analysis = transcript_result.structured_analysis
                sentiment = analysis.get("overall_sentiment", "neutral")
                conf = int(analysis.get("confidence", 0.5) * 100)
                transcript_signal = "bullish" if sentiment == "positive" else ("bearish" if sentiment == "negative" else "neutral")
                transcript_confidence = conf
        except Exception as e:
            logger.warning("EDGAR transcript fetch failed for %s: %s", ticker, e)

        # ── 2. Dark pool activity ──────────────────────────────────────────
        progress.update_status(agent_id, ticker, "Checking dark pool activity")
        dark_pool_result = None
        dark_pool_signal = "neutral"
        dark_pool_confidence = 0
        try:
            dark_pool_result = get_dark_pool_activity(ticker=ticker, end_date=end_date)
            if dark_pool_result:
                dark_pool_signal = dark_pool_result.get("signal", "neutral")
                dark_pool_confidence = dark_pool_result.get("confidence", 0)
        except Exception as e:
            logger.warning("Dark pool fetch failed for %s: %s", ticker, e)

        # ── 3. Aggregate signals ───────────────────────────────────────────
        progress.update_status(agent_id, ticker, "Aggregating alternative data signals")

        signals_and_weights = [
            (transcript_signal, transcript_confidence, 0.6),   # transcript = 60% weight
            (dark_pool_signal, dark_pool_confidence, 0.4),      # dark pool  = 40% weight
        ]

        bull_score = sum(w * c for s, c, w in signals_and_weights if s == "bullish")
        bear_score = sum(w * c for s, c, w in signals_and_weights if s == "bearish")
        neut_score = sum(w * c for s, c, w in signals_and_weights if s == "neutral")

        if bull_score > bear_score and bull_score > neut_score:
            overall_signal = "bullish"
            overall_confidence = int(bull_score)
        elif bear_score > bull_score and bear_score > neut_score:
            overall_signal = "bearish"
            overall_confidence = int(bear_score)
        else:
            overall_signal = "neutral"
            overall_confidence = int(neut_score)

        overall_confidence = max(0, min(100, overall_confidence))

        reasoning_parts = []
        if transcript_result:
            analysis_summary = transcript_result.structured_analysis or {}
            reasoning_parts.append(
                f"Earnings ({transcript_result.form_type} {transcript_result.filing_date}): "
                f"tone={analysis_summary.get('management_tone','unknown')}, "
                f"guidance={analysis_summary.get('guidance','unknown')}"
            )
        if dark_pool_result:
            reasoning_parts.append(
                f"Dark pool ({dark_pool_result.get('provider','N/A')}): "
                f"{dark_pool_result.get('dark_pool_pct', 0):.1%} DP share, "
                f"signal={dark_pool_result.get('signal','neutral')}"
            )
        if not reasoning_parts:
            reasoning_parts.append("No alternative data sources available for this ticker.")

        edgar_analysis[ticker] = {
            "signal": overall_signal,
            "confidence": overall_confidence,
            "reasoning": " | ".join(reasoning_parts),
            "transcript": transcript_result.to_dict() if transcript_result else None,
            "dark_pool": dark_pool_result,
        }

        progress.update_status(agent_id, ticker, "Done", analysis=edgar_analysis[ticker]["reasoning"])

    # ── Emit message ──────────────────────────────────────────────────────
    # Strip non-serialisable parts for the message
    message_content = {
        t: {"signal": v["signal"], "confidence": v["confidence"], "reasoning": v["reasoning"]}
        for t, v in edgar_analysis.items()
    }
    message = HumanMessage(content=json.dumps(message_content), name=agent_id)

    if state.get("metadata", {}).get("show_reasoning"):
        show_agent_reasoning(edgar_analysis, "EDGAR Alternative Data Agent")

    state["data"]["analyst_signals"][agent_id] = message_content
    progress.update_status(agent_id, None, "Done")

    return {
        "messages": state["messages"] + [message],
        "data": state["data"],
    }
