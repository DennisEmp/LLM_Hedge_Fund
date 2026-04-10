"""Alternative Data API — Gap 4E.

GET /data/alternative/{ticker}
  Returns composite alternative data bundle: social sentiment, options flow,
  web traffic, and shipping/supply chain context.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/data")
logger = logging.getLogger(__name__)


@router.get("/alternative/{ticker}")
def get_alternative_data(
    ticker: str,
    include_social: bool = Query(True, description="Include social sentiment"),
    include_options: bool = Query(True, description="Include options flow"),
    include_web: bool = Query(True, description="Include web traffic"),
    include_shipping: bool = Query(True, description="Include shipping context"),
):
    """
    Aggregate alternative data signals for a ticker.

    Returns a composite signal from:
    - Social sentiment (Reddit/X + FinBERT)
    - Options flow (GEX, PCR z-score, dark pool, sweeps)
    - Web traffic (SimilarWeb engagement)
    - Shipping context (BDI + port congestion)
    """
    ticker = ticker.upper().strip()
    if not ticker:
        raise HTTPException(status_code=400, detail="ticker is required")

    try:
        from src.data.alternative.orchestrator import AlternativeDataOrchestrator
        orch = AlternativeDataOrchestrator()

        # Temporarily disable sources the caller doesn't want
        from src.data.alternative import orchestrator as _orch_mod
        if not include_social:
            _orch_mod._cb_states["social_sentiment"].disabled_until = float("inf")
        if not include_options:
            _orch_mod._cb_states["options_flow"].disabled_until = float("inf")
        if not include_web:
            _orch_mod._cb_states["web_traffic"].disabled_until = float("inf")
        if not include_shipping:
            _orch_mod._cb_states["shipping"].disabled_until = float("inf")

        bundle = orch.get_all_signals(ticker)

        # Restore states after fetch
        import time
        for key in ["social_sentiment", "options_flow", "web_traffic", "shipping"]:
            s = _orch_mod._cb_states[key]
            if s.disabled_until == float("inf"):
                s.disabled_until = 0.0

        return _bundle_to_dict(bundle, ticker)

    except Exception as exc:
        logger.error("Alternative data error for %s: %s", ticker, exc)
        raise HTTPException(status_code=500, detail=str(exc))


def _bundle_to_dict(bundle, ticker: str) -> dict:
    """Serialize AlternativeDataBundle to JSON-safe dict."""
    result: dict = {
        "ticker": bundle.ticker,
        "timestamp": bundle.timestamp.isoformat(),
        "composite_signal": bundle.composite_signal,
        "composite_confidence": bundle.composite_confidence,
        "composite_reasoning": bundle.composite_reasoning,
        "active_sources": bundle.active_sources,
        "sources": {},
    }

    if bundle.social_sentiment is not None:
        ss = bundle.social_sentiment
        result["sources"]["social_sentiment"] = {
            "signal": getattr(ss, "signal", "neutral"),
            "confidence": getattr(ss, "confidence", 0),
            "weighted_score": getattr(ss, "weighted_score", 0.0),
            "post_count": getattr(ss, "post_count", 0),
            "reddit_score": getattr(ss, "reddit_score", 0.0),
            "x_score": getattr(ss, "x_score", 0.0),
        }

    if bundle.options_flow is not None:
        of = bundle.options_flow
        result["sources"]["options_flow"] = {
            "signal": getattr(of, "signal", "neutral"),
            "confidence": getattr(of, "confidence", 0),
            "gex": getattr(of, "gex", 0.0),
            "gex_level": getattr(of, "gex_level", "neutral"),
            "pcr_zscore": getattr(of, "pcr_zscore", 0.0),
            "dark_pool_ratio": getattr(of, "dark_pool_ratio", 0.0),
            "sweep_count_1h": getattr(of, "sweep_count_1h", 0),
            "reasoning": getattr(of, "reasoning", ""),
        }

    if bundle.web_traffic is not None:
        wt = bundle.web_traffic
        result["sources"]["web_traffic"] = {
            "signal": getattr(wt, "signal", "neutral"),
            "confidence": getattr(wt, "confidence", 0),
            "domain": getattr(wt, "domain", ""),
            "visits": getattr(wt, "visits", 0),
            "visits_mom_pct": getattr(wt, "visits_mom_pct", 0.0),
            "engagement_score": getattr(wt, "engagement_score", 0.0),
        }

    if bundle.shipping is not None:
        sh = bundle.shipping
        result["sources"]["shipping"] = {
            "signal": getattr(sh, "signal", "neutral"),
            "confidence": getattr(sh, "confidence", 0),
            "bdi_value": getattr(sh, "bdi_value", 0.0),
            "bdi_trend": getattr(sh, "bdi_trend", "stable"),
            "port_congestion_index": getattr(sh, "port_congestion_index", 0.0),
            "supply_chain_stress": getattr(sh, "supply_chain_stress", 0.0),
        }

    return result
