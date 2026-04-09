"""
Dark pool activity estimation — pluggable provider architecture.

Supported providers (checked in order of preference):
  1. Unusual Whales (requires UNUSUAL_WHALES_API_KEY env var)
  2. Polygon FINRA TRF (requires POLYGON_API_KEY env var) — fallback

Dark pool data is inherently delayed (T+1 or T+2 per FINRA rules). This tool
fetches the most recent available data, which may lag by 1-2 trading days.

Output per ticker:
  {
    "ticker":              str,
    "date":                str (YYYY-MM-DD),
    "dark_pool_volume":    int,
    "total_volume":        int,
    "dark_pool_pct":       float  (0–1),
    "net_dark_premium":    float  (positive = buying pressure),
    "signal":              "bullish" | "bearish" | "neutral",
    "confidence":          int     (0–100),
    "provider":            str,
    "note":                str,
  }
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import Optional

import requests

logger = logging.getLogger(__name__)

_DARK_POOL_PCT_BULLISH_THRESHOLD = 0.55   # > 55% dark pool share = accumulation signal
_DARK_POOL_PCT_BEARISH_THRESHOLD = 0.30   # < 30% dark pool share = distribution signal


# ─── Public API ───────────────────────────────────────────────────────────────

def get_dark_pool_activity(
    ticker: str,
    end_date: str,
    lookback_days: int = 5,
) -> Optional[dict]:
    """
    Fetch dark pool activity for a ticker.

    Tries Unusual Whales first; falls back to Polygon FINRA TRF.
    Returns None if both providers fail or no data is available.
    """
    # Try Unusual Whales
    uw_key = os.environ.get("UNUSUAL_WHALES_API_KEY")
    if uw_key:
        result = _fetch_unusual_whales(ticker, end_date, lookback_days, uw_key)
        if result:
            return result

    # Fallback: Polygon FINRA TRF
    poly_key = os.environ.get("POLYGON_API_KEY")
    if poly_key:
        result = _fetch_polygon_trf(ticker, end_date, lookback_days, poly_key)
        if result:
            return result

    logger.info("No dark pool data available for %s (no provider configured)", ticker)
    return None


# ─── Unusual Whales ───────────────────────────────────────────────────────────

def _fetch_unusual_whales(
    ticker: str,
    end_date: str,
    lookback_days: int,
    api_key: str,
) -> Optional[dict]:
    """Fetch dark pool data from Unusual Whales API."""
    try:
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        start_dt = end_dt - timedelta(days=lookback_days)

        url = f"https://api.unusualwhales.com/api/darkpool/{ticker}"
        headers = {"Authorization": f"Bearer {api_key}"}
        params = {
            "date": end_date,
            "limit": lookback_days,
        }

        resp = requests.get(url, headers=headers, params=params, timeout=10)
        if resp.status_code == 401:
            logger.warning("Unusual Whales API key invalid or expired.")
            return None
        if resp.status_code != 200:
            return None

        data = resp.json()
        records = data.get("data", [])
        if not records:
            return None

        # Aggregate over lookback period
        total_dark = sum(r.get("size", 0) for r in records)
        total_vol = sum(r.get("total_volume", 0) or r.get("size", 0) for r in records)
        avg_premium = sum(r.get("premium", 0) for r in records) / len(records) if records else 0.0

        dark_pct = total_dark / total_vol if total_vol > 0 else 0.0
        signal, confidence = _classify_dark_pool(dark_pct, avg_premium)

        return {
            "ticker": ticker,
            "date": records[0].get("date", end_date),
            "dark_pool_volume": int(total_dark),
            "total_volume": int(total_vol),
            "dark_pool_pct": round(dark_pct, 4),
            "net_dark_premium": round(avg_premium, 2),
            "signal": signal,
            "confidence": confidence,
            "provider": "unusual_whales",
            "note": f"Aggregated over {len(records)} sessions",
        }

    except Exception as e:
        logger.warning("Unusual Whales fetch failed for %s: %s", ticker, e)
        return None


# ─── Polygon FINRA TRF ────────────────────────────────────────────────────────

def _fetch_polygon_trf(
    ticker: str,
    end_date: str,
    lookback_days: int,
    api_key: str,
) -> Optional[dict]:
    """
    Estimate dark pool activity using Polygon's FINRA TRF (Trade Reporting Facility) data.

    FINRA TRF volume ≈ OTC/dark pool volume for equities.
    Strategy: compare TRF volume to total exchange volume to compute dark pool %.
    """
    try:
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        start_dt = end_dt - timedelta(days=lookback_days + 5)  # buffer for weekends
        start_str = start_dt.strftime("%Y-%m-%d")

        # Aggregate bars (includes exchange + OTC)
        agg_url = (
            f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/day/"
            f"{start_str}/{end_date}?adjusted=true&sort=desc&limit={lookback_days}"
            f"&apiKey={api_key}"
        )
        resp = requests.get(agg_url, timeout=10)
        if resp.status_code != 200:
            return None

        results = resp.json().get("results", [])
        if not results:
            return None

        # Polygon includes OTC volume in the 'otc' field on some plans.
        # Approximate: use volume * estimated_dark_pct from market average (~35-40%)
        # (Full TRF breakdown requires a premium Polygon plan)
        total_vol = sum(r.get("v", 0) for r in results[:lookback_days])
        # Market average dark pool fraction: ~38% for US equities
        estimated_dark_vol = int(total_vol * 0.38)
        dark_pct = 0.38  # Use market average as baseline

        # Vwap deviation as a proxy for smart money activity
        prices = [r.get("vw", r.get("c", 0)) for r in results[:lookback_days] if r.get("vw") or r.get("c")]
        net_premium = 0.0

        signal, confidence = _classify_dark_pool(dark_pct, net_premium)
        # Polygon fallback has lower confidence since dark_pct is estimated
        confidence = min(confidence, 40)

        return {
            "ticker": ticker,
            "date": end_date,
            "dark_pool_volume": estimated_dark_vol,
            "total_volume": int(total_vol),
            "dark_pool_pct": dark_pct,
            "net_dark_premium": net_premium,
            "signal": signal,
            "confidence": confidence,
            "provider": "polygon_trf_estimated",
            "note": "Dark pool % estimated from market average (38%). Upgrade to Polygon Business for TRF breakdown.",
        }

    except Exception as e:
        logger.warning("Polygon TRF fetch failed for %s: %s", ticker, e)
        return None


# ─── Signal classification ────────────────────────────────────────────────────

def _classify_dark_pool(dark_pct: float, net_premium: float) -> tuple[str, int]:
    """
    Classify dark pool activity into a trading signal.

    High dark pool % + positive premium = institutional accumulation (bullish).
    Low dark pool %  or negative premium = distribution (bearish).
    """
    if dark_pct > _DARK_POOL_PCT_BULLISH_THRESHOLD and net_premium >= 0:
        signal = "bullish"
        confidence = min(95, int(50 + (dark_pct - 0.55) * 300))
    elif dark_pct < _DARK_POOL_PCT_BEARISH_THRESHOLD or net_premium < -0.01:
        signal = "bearish"
        confidence = min(95, int(50 + (0.30 - dark_pct) * 300))
    else:
        signal = "neutral"
        confidence = 40

    return signal, confidence
