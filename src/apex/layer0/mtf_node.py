"""Multi-Timeframe Analysis Node — Gap 7A.

LangGraph node that computes Daily + 4H trend analysis for the traded ticker
and injects the result into ApexState.mtf_analysis.

Runs AFTER futures_context, BEFORE analyst_swarm.
The strategy_selector (L2) reads mtf_analysis to apply a confidence penalty
when timeframes are misaligned.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def run_mtf_node(state: dict) -> dict:
    """
    APEX Layer 0 — Multi-Timeframe Analysis (Gap 7A).

    Reads: ticker, api_keys
    Writes: mtf_analysis
    Fallback: returns empty dict (strategy_selector defaults to no penalty)
    """
    ticker = state.get("ticker", "")
    api_keys = state.get("api_keys") or {}
    api_key = api_keys.get("POLYGON_API_KEY") or os.environ.get("POLYGON_API_KEY", "")

    if not ticker:
        logger.warning("MTF node: no ticker — skipping")
        return {"mtf_analysis": {}}

    try:
        from src.data.timeframe.mtf_analyzer import get_mtf_analysis, mtf_to_state_dict
        snap = get_mtf_analysis(ticker, api_key=api_key)
        mtf_dict = mtf_to_state_dict(snap)

        logger.info(
            "MTF[%s]: daily=%s h4=%s aligned=%s weekly_mom=%.3f",
            ticker,
            snap.daily_bias,
            snap.h4_trend,
            snap.mtf_aligned,
            snap.weekly_momentum,
        )

        return {"mtf_analysis": mtf_dict}

    except Exception as exc:
        logger.warning("MTF node failed for %s (non-fatal): %s", ticker, exc)
        return {"mtf_analysis": {}}
