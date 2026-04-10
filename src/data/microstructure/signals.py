"""Microstructure Signals Aggregator — Gap 5C.

Combines order book and volume profile data into a unified
MicrostructureSignal with direction, confidence, and key_levels.

key_levels dict (used by strategy_selector.py):
  {
    "poc": float,
    "vah": float,
    "val": float,
    "vah_val_position": str,       # "above_vah" | "inside" | "below_val"
    "book_imbalance": float,        # [-1, +1]
    "cumulative_delta": float,
    "spread_bps": float,
    "nearest_imbalance_zone": float | None,   # resistance/support price
    "imbalance_zone_side": str,               # "resistance" | "support" | "none"
  }
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from src.data.microstructure.order_book import fetch_order_book_snapshot, OrderBookSnapshot
from src.data.microstructure.volume_profile import get_volume_profile, VolumeProfileSnapshot

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class MicrostructureSignal:
    ticker: str
    timestamp: datetime
    # Composite direction
    direction: str       # "bullish" | "bearish" | "neutral"
    confidence: int      # 0-100
    # Component sub-signals
    book_signal: str
    book_confidence: int
    volume_signal: str
    volume_confidence: int
    # Key levels for strategy_selector
    key_levels: dict = field(default_factory=dict)
    # Summary
    reasoning: str = ""


# ---------------------------------------------------------------------------
# Aggregator
# ---------------------------------------------------------------------------

def get_microstructure_signal(
    ticker: str,
    spot_price: float = 0.0,
    session_date: Optional[str] = None,
    api_key: str = "",
) -> Optional[MicrostructureSignal]:
    """Fetch order book + volume profile and combine into one signal.

    Parameters
    ----------
    ticker : str
    spot_price : float  — latest price; used to contextualise POC distance
    session_date : str  — YYYY-MM-DD for volume profile; defaults to today
    api_key : str       — Polygon API key; falls back to env var
    """
    api_key = api_key or os.environ.get("POLYGON_API_KEY", "")

    book_snap: Optional[OrderBookSnapshot] = None
    vol_snap: Optional[VolumeProfileSnapshot] = None

    try:
        book_snap = fetch_order_book_snapshot(ticker, api_key)
    except Exception as exc:
        logger.warning("Order book fetch failed for %s: %s", ticker, exc)

    try:
        vol_snap = get_volume_profile(ticker, spot_price, session_date, api_key)
    except Exception as exc:
        logger.warning("Volume profile fetch failed for %s: %s", ticker, exc)

    if book_snap is None and vol_snap is None:
        return None

    # Resolve spot price from available data
    if spot_price <= 0:
        if book_snap:
            spot_price = book_snap.mid_price
        elif vol_snap:
            spot_price = vol_snap.spot_price

    # -----------------------------------------------------------------------
    # Build key_levels
    # -----------------------------------------------------------------------
    key_levels: dict = {}

    if vol_snap:
        key_levels["poc"] = vol_snap.poc
        key_levels["vah"] = vol_snap.vah
        key_levels["val"] = vol_snap.val
        key_levels["vah_val_position"] = vol_snap.vah_val_position
        key_levels["cumulative_delta"] = vol_snap.cumulative_delta
        key_levels["delta_trend"] = vol_snap.delta_trend
        key_levels["absorption_score"] = vol_snap.absorption_score
        key_levels["sweep_detected"] = vol_snap.sweep_detected
        key_levels["sweep_direction"] = vol_snap.sweep_direction
        key_levels["poc_distance_pct"] = vol_snap.poc_distance_pct
    else:
        key_levels["vah_val_position"] = "unknown"

    if book_snap:
        key_levels["book_imbalance"] = book_snap.book_imbalance
        key_levels["spread_bps"] = book_snap.bid_ask_spread_bps
        key_levels["effective_spread_bps"] = book_snap.effective_spread_bps
        key_levels["quote_stuffing_score"] = book_snap.quote_stuffing_score
        key_levels["best_bid"] = book_snap.best_bid
        key_levels["best_ask"] = book_snap.best_ask
    else:
        key_levels["book_imbalance"] = 0.0
        key_levels["spread_bps"] = 0.0

    # Nearest imbalance zone (resistance above / support below)
    key_levels.update(_compute_imbalance_zone(
        spot=spot_price,
        book_snap=book_snap,
        vol_snap=vol_snap,
    ))

    # -----------------------------------------------------------------------
    # Aggregate signals
    # -----------------------------------------------------------------------
    book_sig = book_snap.signal if book_snap else "neutral"
    book_conf = book_snap.confidence if book_snap else 30
    vol_sig = vol_snap.signal if vol_snap else "neutral"
    vol_conf = vol_snap.confidence if vol_snap else 30

    direction, confidence, reasoning = _combine_signals(
        book_sig, book_conf, vol_sig, vol_conf, key_levels
    )

    return MicrostructureSignal(
        ticker=ticker.upper(),
        timestamp=datetime.now(timezone.utc),
        direction=direction,
        confidence=confidence,
        book_signal=book_sig,
        book_confidence=book_conf,
        volume_signal=vol_sig,
        volume_confidence=vol_conf,
        key_levels=key_levels,
        reasoning=reasoning,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compute_imbalance_zone(
    spot: float,
    book_snap: Optional[OrderBookSnapshot],
    vol_snap: Optional[VolumeProfileSnapshot],
) -> dict:
    """Find the nearest significant price level above/below spot."""
    levels_above: list[float] = []
    levels_below: list[float] = []

    if vol_snap:
        if vol_snap.vah > spot:
            levels_above.append(vol_snap.vah)
        if vol_snap.val < spot:
            levels_below.append(vol_snap.val)
        if vol_snap.poc > spot:
            levels_above.append(vol_snap.poc)
        elif vol_snap.poc < spot:
            levels_below.append(vol_snap.poc)

    if book_snap and book_snap.asks:
        # Large ask cluster = resistance
        big_ask = max(book_snap.asks, key=lambda l: l.size, default=None)
        if big_ask and big_ask.price > spot:
            levels_above.append(big_ask.price)

    if book_snap and book_snap.bids:
        # Large bid cluster = support
        big_bid = max(book_snap.bids, key=lambda l: l.size, default=None)
        if big_bid and big_bid.price < spot:
            levels_below.append(big_bid.price)

    nearest_above = min(levels_above) if levels_above else None
    nearest_below = max(levels_below) if levels_below else None

    # Choose the closer one
    if nearest_above and nearest_below:
        dist_above = nearest_above - spot
        dist_below = spot - nearest_below
        if dist_above <= dist_below:
            return {"nearest_imbalance_zone": nearest_above, "imbalance_zone_side": "resistance"}
        else:
            return {"nearest_imbalance_zone": nearest_below, "imbalance_zone_side": "support"}
    elif nearest_above:
        return {"nearest_imbalance_zone": nearest_above, "imbalance_zone_side": "resistance"}
    elif nearest_below:
        return {"nearest_imbalance_zone": nearest_below, "imbalance_zone_side": "support"}
    return {"nearest_imbalance_zone": None, "imbalance_zone_side": "none"}


_SIG_SCORE = {"bullish": 1, "neutral": 0, "bearish": -1}


def _combine_signals(
    book_sig: str, book_conf: int,
    vol_sig: str, vol_conf: int,
    key_levels: dict,
) -> tuple[str, int, str]:
    """Weighted combination of book + volume signals."""
    reasons: list[str] = []

    # Weighted vote (book = 40%, volume = 60%)
    book_vote = _SIG_SCORE.get(book_sig, 0) * (book_conf / 100) * 0.40
    vol_vote = _SIG_SCORE.get(vol_sig, 0) * (vol_conf / 100) * 0.60
    combined = book_vote + vol_vote  # in [-1, +1]

    # Boost/dampen based on key_levels
    imbalance = key_levels.get("book_imbalance", 0.0)
    if imbalance > 0.3:
        combined += 0.1
        reasons.append(f"Strong bid imbalance ({imbalance:.2f})")
    elif imbalance < -0.3:
        combined -= 0.1
        reasons.append(f"Strong ask imbalance ({imbalance:.2f})")

    if key_levels.get("sweep_detected") and key_levels.get("sweep_direction") == "up":
        combined += 0.05
        reasons.append("Upward sweep detected")
    elif key_levels.get("sweep_detected") and key_levels.get("sweep_direction") == "down":
        combined -= 0.05
        reasons.append("Downward sweep detected")

    stuffing = key_levels.get("quote_stuffing_score", 0.0)
    if stuffing > 0.6:
        combined *= 0.8
        reasons.append(f"Quote stuffing detected ({stuffing:.2f}) — signal dampened")

    combined = max(-1.0, min(1.0, combined))

    if combined >= 0.15:
        direction = "bullish"
        confidence = min(90, int(40 + combined * 80))
        reasons.insert(0, f"Book ({book_sig}) + Volume ({vol_sig}) both lean bullish")
    elif combined <= -0.15:
        direction = "bearish"
        confidence = min(90, int(40 + abs(combined) * 80))
        reasons.insert(0, f"Book ({book_sig}) + Volume ({vol_sig}) both lean bearish")
    else:
        direction = "neutral"
        confidence = 35
        reasons.insert(0, "Mixed microstructure signals")

    return direction, confidence, "; ".join(reasons)
