"""Futures Context Node — Gap 7B.

LangGraph node that runs after global_regime and injects futures market
context (ES, NQ, CL, GC) into ApexState.futures_context.

Also enriches state["global_regime"] with overnight_bias and risk_on flag
so that Layer 0 regime data is fully populated before Layer 1 starts.

Runs AFTER global_regime, BEFORE mtf_analysis.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def run_futures_context_node(state: dict) -> dict:
    """
    APEX Layer 0 — Futures Context (Gap 7B).

    Reads: ticker (ignored — futures are market-wide), api_keys
    Writes: futures_context, enriches global_regime
    Fallback: returns empty dicts (never blocks the pipeline)
    """
    api_keys = state.get("api_keys") or {}
    api_key = api_keys.get("POLYGON_API_KEY") or os.environ.get("POLYGON_API_KEY", "")

    try:
        from src.data.assets.futures import get_futures_context, futures_to_state_dict
        ctx = get_futures_context(api_key=api_key)
        futures_dict = futures_to_state_dict(ctx)

        # Enrich global_regime with overnight bias and risk_on
        regime_enrichment = {
            "futures_risk_on": ctx.risk_on,
            "overnight_bias": ctx.overnight_bias,
            "es_trend_4h": ctx.es_trend_4h,
            "gc_trend": ctx.gc_trend,
        }
        existing_regime = dict(state.get("global_regime") or {})
        existing_regime.update(regime_enrichment)

        logger.info(
            "Futures context: ES=%s overnight=%s risk_on=%s NQ=%s CL=%s GC=%s",
            ctx.es_trend_4h, ctx.overnight_bias, ctx.risk_on,
            ctx.nq_bias, ctx.cl_trend, ctx.gc_trend,
        )

        return {
            "futures_context": futures_dict,
            "global_regime": existing_regime,
        }

    except Exception as exc:
        logger.warning("Futures context node failed (non-fatal): %s", exc)
        return {
            "futures_context": {},
            "global_regime": state.get("global_regime") or {},
        }
