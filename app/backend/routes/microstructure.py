"""Microstructure API — Gap 5F.

GET /microstructure/book/{ticker}          — order book snapshot
GET /microstructure/volume-profile/{ticker} — volume profile (POC/VAH/VAL)
GET /microstructure/signals/{ticker}       — composite microstructure signal
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/microstructure")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Order Book
# ---------------------------------------------------------------------------

@router.get("/book/{ticker}")
def get_order_book(
    ticker: str,
    api_key: Optional[str] = Query(None, description="Polygon API key (overrides env)"),
):
    """
    Fetch a one-shot NBBO order book snapshot from Polygon REST.

    Returns: best bid/ask, mid price, spread bps, book imbalance,
             effective spread, and a directional signal.
    """
    ticker = ticker.upper().strip()
    try:
        from src.data.microstructure.order_book import fetch_order_book_snapshot
        snap = fetch_order_book_snapshot(ticker, api_key or "")
        if snap is None:
            raise HTTPException(status_code=503, detail=f"Order book data unavailable for {ticker}")
        return {
            "ticker": snap.ticker,
            "timestamp": snap.timestamp.isoformat(),
            "best_bid": snap.best_bid,
            "best_ask": snap.best_ask,
            "bid_size": snap.bid_size,
            "ask_size": snap.ask_size,
            "mid_price": snap.mid_price,
            "bid_ask_spread_bps": snap.bid_ask_spread_bps,
            "book_imbalance": snap.book_imbalance,
            "quote_stuffing_score": snap.quote_stuffing_score,
            "effective_spread_bps": snap.effective_spread_bps,
            "signal": snap.signal,
            "confidence": snap.confidence,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Order book error for %s: %s", ticker, exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Volume Profile
# ---------------------------------------------------------------------------

@router.get("/volume-profile/{ticker}")
def get_volume_profile(
    ticker: str,
    spot_price: float = Query(0.0, description="Current spot price for context"),
    session_date: Optional[str] = Query(None, description="YYYY-MM-DD; defaults to today"),
    api_key: Optional[str] = Query(None, description="Polygon API key (overrides env)"),
):
    """
    Compute intraday volume profile: POC, VAH, VAL, cumulative delta,
    absorption score, sweep detection, and price context vs value area.
    """
    ticker = ticker.upper().strip()
    try:
        from src.data.microstructure.volume_profile import get_volume_profile as _get_vp
        snap = _get_vp(ticker, spot_price, session_date, api_key or "")
        if snap is None:
            raise HTTPException(status_code=503, detail=f"Volume profile unavailable for {ticker}")
        return {
            "ticker": snap.ticker,
            "date": snap.date,
            "poc": snap.poc,
            "vah": snap.vah,
            "val": snap.val,
            "value_area_volume_pct": snap.value_area_volume_pct,
            "cumulative_delta": snap.cumulative_delta,
            "delta_trend": snap.delta_trend,
            "absorption_score": snap.absorption_score,
            "sweep_detected": snap.sweep_detected,
            "sweep_direction": snap.sweep_direction,
            "spot_price": snap.spot_price,
            "poc_distance_pct": snap.poc_distance_pct,
            "vah_val_position": snap.vah_val_position,
            "signal": snap.signal,
            "confidence": snap.confidence,
            "reasoning": snap.reasoning,
            "timestamp": snap.timestamp.isoformat(),
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Volume profile error for %s: %s", ticker, exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Composite Microstructure Signal
# ---------------------------------------------------------------------------

@router.get("/signals/{ticker}")
def get_microstructure_signals(
    ticker: str,
    spot_price: float = Query(0.0, description="Current spot price"),
    session_date: Optional[str] = Query(None, description="YYYY-MM-DD; defaults to today"),
    api_key: Optional[str] = Query(None, description="Polygon API key (overrides env)"),
):
    """
    Combined microstructure signal: order book + volume profile → direction,
    confidence, and full key_levels dict (used by strategy_selector).
    """
    ticker = ticker.upper().strip()
    try:
        from src.data.microstructure.signals import get_microstructure_signal
        sig = get_microstructure_signal(ticker, spot_price, session_date, api_key or "")
        if sig is None:
            raise HTTPException(status_code=503, detail=f"Microstructure data unavailable for {ticker}")
        return {
            "ticker": sig.ticker,
            "timestamp": sig.timestamp.isoformat(),
            "direction": sig.direction,
            "confidence": sig.confidence,
            "book_signal": sig.book_signal,
            "book_confidence": sig.book_confidence,
            "volume_signal": sig.volume_signal,
            "volume_confidence": sig.volume_confidence,
            "key_levels": sig.key_levels,
            "reasoning": sig.reasoning,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Microstructure signals error for %s: %s", ticker, exc)
        raise HTTPException(status_code=500, detail=str(exc))
