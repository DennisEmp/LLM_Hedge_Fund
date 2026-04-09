"""Volume Profile — Microstructure Analysis — Gap 5B.

Computes:
  - Volume Profile (POC, VAH, VAL — 70% value area)
  - Cumulative delta (buy volume - sell volume)
  - Lee-Ready algorithm for aggressor side inference
  - Absorption score (large volume at level with small price movement)
  - Sweep detection (rapid price movement through multiple levels)

Data source: Polygon.io REST (1-minute aggregates for intraday,
             or tick-level trades for precise Lee-Ready).
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta, timezone
from typing import Optional

import requests

logger = logging.getLogger(__name__)

_POLY_BASE = "https://api.polygon.io"
_VALUE_AREA_PCT = 0.70       # 70% of total volume = value area
_BUCKET_WIDTH_PCT = 0.001    # 0.1% price bucket width
_MIN_BARS = 10               # minimum bars to compute a meaningful profile
_SWEEP_MOVE_PCT = 0.003      # 0.3% move within one bar = potential sweep


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class PriceBucket:
    price_low: float
    price_high: float
    volume: float
    buy_volume: float = 0.0
    sell_volume: float = 0.0

    @property
    def mid(self) -> float:
        return (self.price_low + self.price_high) / 2.0

    @property
    def delta(self) -> float:
        return self.buy_volume - self.sell_volume


@dataclass
class VolumeProfileSnapshot:
    ticker: str
    date: str
    # Value area
    poc: float                  # Point of Control (highest volume price)
    vah: float                  # Value Area High
    val: float                  # Value Area Low
    value_area_volume_pct: float  # actual % captured in VAH/VAL range
    # Delta
    cumulative_delta: float     # buy_vol - sell_vol for session
    delta_trend: str            # "positive" | "negative" | "neutral"
    # Signals
    absorption_score: float     # 0-1; high volume + small price range = absorption
    sweep_detected: bool        # rapid price move through multiple levels
    sweep_direction: str        # "up" | "down" | "none"
    # Current price context
    spot_price: float
    poc_distance_pct: float     # (spot - poc) / poc
    vah_val_position: str       # "above_vah" | "inside" | "below_val"
    # Signal
    signal: str
    confidence: int
    reasoning: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Lee-Ready algorithm
# ---------------------------------------------------------------------------

def _lee_ready_side(trade_price: float, bid: float, ask: float,
                    prev_trade: float = 0.0) -> str:
    """Classify trade as 'buy' or 'sell' using Lee-Ready (1991).

    Rules (in order):
    1. If price > ask midpoint → buyer-initiated (buy)
    2. If price < ask midpoint → seller-initiated (sell)
    3. If price == midpoint → tick test: compare to previous trade
    """
    mid = (bid + ask) / 2.0 if bid > 0 and ask > 0 else 0.0

    if mid > 0:
        if trade_price > mid:
            return "buy"
        elif trade_price < mid:
            return "sell"

    # Tick test fallback
    if prev_trade > 0:
        if trade_price > prev_trade:
            return "buy"
        elif trade_price < prev_trade:
            return "sell"

    return "buy"  # default: assume buy on exact midpoint


# ---------------------------------------------------------------------------
# Profile builder
# ---------------------------------------------------------------------------

def _build_profile(bars: list[dict], spot_price: float) -> dict:
    """Build volume profile buckets from OHLCV bars.

    Each bar contributes its volume distributed across the bar's price range.
    Buy/sell split estimated from close position within bar:
      - close > (high+low)/2 → majority buy
      - close < (high+low)/2 → majority sell
    """
    if not bars:
        return {}

    # Determine bucket size based on price range
    all_prices = [b.get("c", 0) for b in bars if b.get("c", 0) > 0]
    if not all_prices:
        return {}

    base_price = spot_price if spot_price > 0 else all_prices[-1]
    bucket_size = base_price * _BUCKET_WIDTH_PCT

    buckets: dict[int, PriceBucket] = {}

    cumulative_delta = 0.0
    sweep_bars = []

    for bar in bars:
        o = float(bar.get("o", 0) or 0)
        h = float(bar.get("h", 0) or 0)
        low = float(bar.get("l", 0) or 0)
        c = float(bar.get("c", 0) or 0)
        vol = float(bar.get("v", 0) or 0)

        if h <= 0 or low <= 0 or vol <= 0:
            continue

        bar_range = h - low
        price_range_pct = bar_range / c if c > 0 else 0.0

        # Estimate buy/sell from close position in bar
        mid_bar = (h + low) / 2.0
        if c > mid_bar:
            buy_ratio = 0.6 + 0.2 * min(1.0, (c - mid_bar) / (bar_range + 1e-9))
        else:
            buy_ratio = 0.4 - 0.2 * min(1.0, (mid_bar - c) / (bar_range + 1e-9))
        buy_ratio = max(0.1, min(0.9, buy_ratio))

        buy_vol = vol * buy_ratio
        sell_vol = vol * (1.0 - buy_ratio)
        cumulative_delta += buy_vol - sell_vol

        # Sweep detection
        if price_range_pct >= _SWEEP_MOVE_PCT:
            sweep_bars.append({"direction": "up" if c > o else "down", "range_pct": price_range_pct})

        # Distribute volume across price range in buckets
        n_buckets = max(1, round(bar_range / bucket_size))
        vol_per_bucket = vol / n_buckets
        bvol_per_bucket = buy_vol / n_buckets
        svol_per_bucket = sell_vol / n_buckets

        for i in range(n_buckets):
            price_at = low + i * bucket_size
            bucket_idx = int(price_at / bucket_size)
            if bucket_idx not in buckets:
                p_low = bucket_idx * bucket_size
                buckets[bucket_idx] = PriceBucket(
                    price_low=p_low,
                    price_high=p_low + bucket_size,
                    volume=0.0,
                )
            buckets[bucket_idx].volume += vol_per_bucket
            buckets[bucket_idx].buy_volume += bvol_per_bucket
            buckets[bucket_idx].sell_volume += svol_per_bucket

    if not buckets:
        return {}

    sorted_buckets = sorted(buckets.values(), key=lambda b: b.volume, reverse=True)
    total_vol = sum(b.volume for b in buckets.values())

    # POC
    poc_bucket = sorted_buckets[0]
    poc = poc_bucket.mid

    # Value area: expand from POC until 70% of volume captured
    sorted_by_price = sorted(buckets.values(), key=lambda b: b.price_low)
    poc_idx = next(i for i, b in enumerate(sorted_by_price) if b.price_low == poc_bucket.price_low)

    va_vol = poc_bucket.volume
    lo_idx = poc_idx
    hi_idx = poc_idx

    while va_vol < total_vol * _VALUE_AREA_PCT:
        # Expand: choose side with larger adjacent bucket
        lo_vol = sorted_by_price[lo_idx - 1].volume if lo_idx > 0 else 0.0
        hi_vol = sorted_by_price[hi_idx + 1].volume if hi_idx < len(sorted_by_price) - 1 else 0.0

        if hi_vol >= lo_vol and hi_idx < len(sorted_by_price) - 1:
            hi_idx += 1
            va_vol += sorted_by_price[hi_idx].volume
        elif lo_idx > 0:
            lo_idx -= 1
            va_vol += sorted_by_price[lo_idx].volume
        else:
            break

    vah = sorted_by_price[hi_idx].price_high
    val = sorted_by_price[lo_idx].price_low
    va_pct = va_vol / total_vol if total_vol > 0 else 0.0

    # Absorption: high volume + small price range bars
    absorption_bars = [b for b in bars
                       if float(b.get("v", 0)) > total_vol / max(len(bars), 1) * 1.5
                       and (float(b.get("h", 0)) - float(b.get("l", 0))) / (float(b.get("c", 1)) or 1) < 0.005]
    absorption_score = min(1.0, len(absorption_bars) / max(len(bars), 1) * 5)

    # Sweep signal
    sweep_detected = len(sweep_bars) >= 2
    if sweep_detected:
        up_count = sum(1 for s in sweep_bars if s["direction"] == "up")
        sweep_direction = "up" if up_count > len(sweep_bars) / 2 else "down"
    else:
        sweep_direction = "none"

    return {
        "poc": poc,
        "vah": vah,
        "val": val,
        "va_pct": va_pct,
        "cumulative_delta": cumulative_delta,
        "total_volume": total_vol,
        "absorption_score": round(absorption_score, 4),
        "sweep_detected": sweep_detected,
        "sweep_direction": sweep_direction,
    }


# ---------------------------------------------------------------------------
# Signal classification
# ---------------------------------------------------------------------------

def _classify_volume_profile(
    spot: float, poc: float, vah: float, val: float,
    delta: float, total_vol: float, absorption: float, sweep: bool, sweep_dir: str
) -> tuple[str, int, str]:
    """Return (signal, confidence, reasoning)."""
    reasons = []
    score = 0.0

    poc_dist = (spot - poc) / poc if poc > 0 else 0.0

    # Price vs value area
    if spot > vah:
        score += 0.2
        reasons.append(f"Price above VAH ({vah:.2f}) — breakout zone")
        vah_val_pos = "above_vah"
    elif spot < val:
        score -= 0.2
        reasons.append(f"Price below VAL ({val:.2f}) — breakdown zone")
        vah_val_pos = "below_val"
    else:
        vah_val_pos = "inside"
        reasons.append("Price inside value area")

    # Price vs POC
    if poc_dist > 0.005:
        score += 0.1
        reasons.append(f"Price {poc_dist:.1%} above POC")
    elif poc_dist < -0.005:
        score -= 0.1
        reasons.append(f"Price {abs(poc_dist):.1%} below POC")

    # Cumulative delta
    if total_vol > 0:
        delta_ratio = delta / total_vol
        if delta_ratio > 0.1:
            score += 0.3
            reasons.append(f"Positive delta ({delta_ratio:.1%}): buy-side dominant")
        elif delta_ratio < -0.1:
            score -= 0.3
            reasons.append(f"Negative delta ({delta_ratio:.1%}): sell-side dominant")

    # Absorption
    if absorption > 0.5:
        reasons.append(f"High absorption score ({absorption:.2f}): price may stabilize")
        score *= 0.7  # dampen when absorption detected

    # Sweep
    if sweep:
        if sweep_dir == "up":
            score += 0.2
            reasons.append("Upward sweep detected: aggressive buying")
        else:
            score -= 0.2
            reasons.append("Downward sweep detected: aggressive selling")

    score = max(-1.0, min(1.0, score))

    if score >= 0.2:
        sig, conf = "bullish", min(85, int(45 + score * 70))
    elif score <= -0.2:
        sig, conf = "bearish", min(85, int(45 + abs(score) * 70))
    else:
        sig, conf = "neutral", 35

    return sig, conf, "; ".join(reasons) or "No significant volume profile signal"


# ---------------------------------------------------------------------------
# Polygon data fetch
# ---------------------------------------------------------------------------

def _fetch_intraday_bars(ticker: str, api_key: str, session_date: str) -> list[dict]:
    """Fetch 1-minute OHLCV bars for the given session date."""
    try:
        url = f"{_POLY_BASE}/v2/aggs/ticker/{ticker}/range/1/minute/{session_date}/{session_date}"
        resp = requests.get(url, params={
            "adjusted": "true",
            "sort": "asc",
            "limit": 500,
            "apiKey": api_key,
        }, timeout=15)

        if resp.status_code != 200:
            return []
        return resp.json().get("results", [])
    except Exception as exc:
        logger.warning("Polygon intraday bars failed for %s: %s", ticker, exc)
        return []


def _fetch_daily_bars(ticker: str, api_key: str, lookback_days: int = 5) -> list[dict]:
    """Fetch daily bars as fallback when intraday data unavailable."""
    try:
        end = datetime.now().strftime("%Y-%m-%d")
        start = (datetime.now() - timedelta(days=lookback_days + 5)).strftime("%Y-%m-%d")
        url = f"{_POLY_BASE}/v2/aggs/ticker/{ticker}/range/1/day/{start}/{end}"
        resp = requests.get(url, params={
            "adjusted": "true",
            "sort": "asc",
            "limit": lookback_days,
            "apiKey": api_key,
        }, timeout=10)
        if resp.status_code != 200:
            return []
        return resp.json().get("results", [])
    except Exception as exc:
        logger.warning("Polygon daily bars failed for %s: %s", ticker, exc)
        return []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_volume_profile(
    ticker: str,
    spot_price: float = 0.0,
    session_date: Optional[str] = None,
    api_key: str = "",
) -> Optional[VolumeProfileSnapshot]:
    """Compute volume profile for the given ticker and session date.

    Parameters
    ----------
    ticker : str
    spot_price : float  — current price (used for context, not required)
    session_date : str  — YYYY-MM-DD, defaults to today
    api_key : str       — Polygon API key; falls back to env var
    """
    api_key = api_key or os.environ.get("POLYGON_API_KEY", "")
    session_date = session_date or datetime.now().strftime("%Y-%m-%d")

    bars = _fetch_intraday_bars(ticker, api_key, session_date) if api_key else []
    if len(bars) < _MIN_BARS:
        bars = _fetch_daily_bars(ticker, api_key)

    if not bars:
        logger.warning("No bars available for volume profile: %s", ticker)
        return None

    # Use last close as spot if not provided
    if spot_price <= 0 and bars:
        spot_price = float(bars[-1].get("c", 0) or 0)

    profile = _build_profile(bars, spot_price)
    if not profile:
        return None

    poc = profile["poc"]
    vah = profile["vah"]
    val = profile["val"]
    delta = profile["cumulative_delta"]
    total_vol = profile["total_volume"]

    poc_dist = (spot_price - poc) / poc if poc > 0 else 0.0
    if spot_price > vah:
        vah_val_pos = "above_vah"
    elif spot_price < val:
        vah_val_pos = "below_val"
    else:
        vah_val_pos = "inside"

    delta_trend = "positive" if delta > total_vol * 0.05 else ("negative" if delta < -total_vol * 0.05 else "neutral")

    signal, confidence, reasoning = _classify_volume_profile(
        spot=spot_price, poc=poc, vah=vah, val=val,
        delta=delta, total_vol=total_vol,
        absorption=profile["absorption_score"],
        sweep=profile["sweep_detected"],
        sweep_dir=profile["sweep_direction"],
    )

    return VolumeProfileSnapshot(
        ticker=ticker.upper(),
        date=session_date,
        poc=round(poc, 4),
        vah=round(vah, 4),
        val=round(val, 4),
        value_area_volume_pct=round(profile["va_pct"] * 100, 1),
        cumulative_delta=round(delta, 0),
        delta_trend=delta_trend,
        absorption_score=profile["absorption_score"],
        sweep_detected=profile["sweep_detected"],
        sweep_direction=profile["sweep_direction"],
        spot_price=spot_price,
        poc_distance_pct=round(poc_dist * 100, 2),
        vah_val_position=vah_val_pos,
        signal=signal,
        confidence=confidence,
        reasoning=reasoning,
    )
