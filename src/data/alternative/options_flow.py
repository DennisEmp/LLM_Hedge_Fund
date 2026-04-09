"""Options Flow — Institutional Smart Money Detection — Gap 4B.

Enhancements over the base dark_pool.py:
  - GEX (Gamma Exposure): sum(gamma * OI * 100 * spot²) for calls and puts
  - PCR z-score: normalized put/call ratio vs 60-day history
  - dark_pool_ratio + dp_ratio_change_5d (acceleration signal)
  - Sweep order detection and block trade filtering
  - Polygon Options API as fallback/primary data source

All computations are read-only; no broker integration.
"""
from __future__ import annotations

import logging
import math
import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests

logger = logging.getLogger(__name__)

_UW_BASE = "https://api.unusualwhales.com/api"
_POLY_BASE = "https://api.polygon.io"
_BLOCK_TRADE_PREMIUM = 500_000    # $500k minimum for "large block"
_SWEEP_VOLUME_MULTIPLIER = 3.0    # volume/OI ratio threshold for unusual activity
_PCR_LOOKBACK_DAYS = 60
_GEX_NEARBY_STRIKES = 10          # number of strikes around ATM for GEX


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

from dataclasses import dataclass, field


@dataclass
class OptionsFlowSnapshot:
    ticker: str
    date: str
    # Gamma exposure
    gex: float                    # net GEX in $ (positive = call-heavy, negative = put-heavy)
    gex_level: str                # "positive" | "negative" | "near_zero"
    # Put/call ratios
    pcr_volume: float             # put/call ratio by volume
    pcr_oi: float                 # put/call ratio by open interest
    pcr_zscore: float             # normalized vs 60d history
    # Dark pool
    dark_pool_ratio: float        # dark_pool_volume / total_volume
    dp_ratio_change_5d: float     # 5-day change in dark_pool_ratio
    # Smart money
    sweep_count_1h: int           # number of sweep orders in last hour
    block_trade_count: int        # large block trades (> $500k premium)
    unusual_activity_score: float  # 0-1 composite
    # Signal
    signal: str
    confidence: int
    reasoning: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Unusual Whales Options Flow
# ---------------------------------------------------------------------------

def _fetch_uw_options(ticker: str, api_key: str) -> dict:
    """Fetch options flow data from Unusual Whales."""
    try:
        headers = {"Authorization": f"Bearer {api_key}"}

        # Recent options activity
        url = f"{_UW_BASE}/stock/{ticker}/options-flow"
        resp = requests.get(url, headers=headers, params={"limit": 200}, timeout=10)
        if resp.status_code != 200:
            return {}

        data = resp.json().get("data", [])
        if not data:
            return {}

        now = datetime.now(timezone.utc)
        cutoff_1h = now - timedelta(hours=1)

        sweeps = 0
        blocks = 0
        call_premium = 0.0
        put_premium = 0.0
        unusual_score = 0.0
        unusual_count = 0

        for flow in data:
            try:
                premium = float(flow.get("premium", 0) or 0)
                vol = float(flow.get("volume", 0) or 0)
                oi = float(flow.get("open_interest", 1) or 1)
                opt_type = (flow.get("option_type") or "").lower()
                is_sweep = flow.get("is_sweep", False) or flow.get("type") == "sweep"
                filled_at_str = flow.get("filled_at") or flow.get("updated") or ""

                if opt_type == "call":
                    call_premium += premium
                elif opt_type == "put":
                    put_premium += premium

                if is_sweep:
                    try:
                        if filled_at_str:
                            fa = datetime.fromisoformat(filled_at_str.replace("Z", "+00:00"))
                            if fa >= cutoff_1h:
                                sweeps += 1
                    except Exception:
                        sweeps += 1  # count if can't parse time

                if premium >= _BLOCK_TRADE_PREMIUM:
                    blocks += 1

                if vol > 0 and oi > 0 and vol / oi >= _SWEEP_VOLUME_MULTIPLIER:
                    unusual_score += min(1.0, (vol / oi) / 10.0)
                    unusual_count += 1

            except Exception:
                continue

        final_unusual = (unusual_score / unusual_count) if unusual_count > 0 else 0.0
        total_premium = call_premium + put_premium
        pcr_premium = put_premium / call_premium if call_premium > 1 else 1.0

        return {
            "sweep_count_1h": sweeps,
            "block_trade_count": blocks,
            "pcr_volume": pcr_premium,
            "call_premium": call_premium,
            "put_premium": put_premium,
            "unusual_activity_score": round(final_unusual, 4),
        }

    except Exception as exc:
        logger.warning("UW options flow failed for %s: %s", ticker, exc)
        return {}


# ---------------------------------------------------------------------------
# PCR via Polygon Options
# ---------------------------------------------------------------------------

def _fetch_polygon_options_pcr(ticker: str, api_key: str, spot_price: float) -> dict:
    """Compute PCR volume and OI from Polygon options contracts."""
    try:
        # Get contracts with volume/OI for today
        url = f"{_POLY_BASE}/v3/reference/options/contracts"
        params = {
            "underlying_ticker": ticker,
            "expired": "false",
            "limit": 250,
            "apiKey": api_key,
        }
        resp = requests.get(url, params=params, timeout=10)
        if resp.status_code != 200:
            return {}

        contracts = resp.json().get("results", [])
        if not contracts:
            return {}

        call_vol = 0.0
        put_vol = 0.0
        call_oi = 0.0
        put_oi = 0.0
        gex = 0.0
        nearby = []

        for c in contracts:
            strike = float(c.get("strike_price", 0) or 0)
            if strike == 0:
                continue
            if abs(strike - spot_price) / max(spot_price, 1) > 0.15:
                continue  # skip far OTM (>15% from spot)

            opt_type = (c.get("contract_type") or "").lower()
            vol = float(c.get("day", {}).get("volume", 0) or 0)
            oi = float(c.get("open_interest", 0) or 0)
            # Approximate gamma as 0.01 (simplified — full Greeks need live feed)
            gamma = 0.01

            if opt_type == "call":
                call_vol += vol
                call_oi += oi
                gex += gamma * oi * 100 * spot_price ** 2
            elif opt_type == "put":
                put_vol += vol
                put_oi += oi
                gex -= gamma * oi * 100 * spot_price ** 2

        pcr_vol = put_vol / call_vol if call_vol > 0 else 1.0
        pcr_oi  = put_oi  / call_oi  if call_oi  > 0 else 1.0

        return {
            "pcr_volume": round(pcr_vol, 4),
            "pcr_oi": round(pcr_oi, 4),
            "gex": round(gex, 0),
        }

    except Exception as exc:
        logger.warning("Polygon options PCR failed for %s: %s", ticker, exc)
        return {}


# ---------------------------------------------------------------------------
# PCR Z-score (requires historical data)
# ---------------------------------------------------------------------------

def _compute_pcr_zscore(ticker: str, current_pcr: float, api_key: str) -> float:
    """Compute z-score of current PCR vs 60-day history using Polygon aggregates."""
    try:
        url = f"{_POLY_BASE}/v2/aggs/ticker/{ticker}/range/1/day"
        end = datetime.now().strftime("%Y-%m-%d")
        start = (datetime.now() - timedelta(days=_PCR_LOOKBACK_DAYS + 10)).strftime("%Y-%m-%d")
        params = {"adjusted": "true", "sort": "desc", "limit": _PCR_LOOKBACK_DAYS, "apiKey": api_key}
        resp = requests.get(f"{url}/{start}/{end}", params=params, timeout=10)
        if resp.status_code != 200 or not resp.json().get("results"):
            return 0.0

        # We approximate historical PCR from volume data as a rough proxy
        # (full historical PCR would need options snapshot history)
        results = resp.json()["results"]
        n = len(results)
        if n < 10:
            return 0.0

        # Use close/vwap ratio as a very rough proxy for put/call sentiment
        proxy_pcrs = [1.0 / (r.get("vw", r.get("c", 1)) / r.get("c", 1))
                      if r.get("c", 0) > 0 else 1.0 for r in results]
        mean = sum(proxy_pcrs) / n
        std = math.sqrt(sum((p - mean) ** 2 for p in proxy_pcrs) / (n - 1))

        if std < 1e-9:
            return 0.0
        return round((current_pcr - mean) / std, 3)

    except Exception as exc:
        logger.debug("PCR z-score computation failed: %s", exc)
        return 0.0


# ---------------------------------------------------------------------------
# Dark Pool Ratio with 5-day change
# ---------------------------------------------------------------------------

def _get_dark_pool_ratio(ticker: str, lookback_days: int = 5) -> tuple[float, float]:
    """Returns (current_dp_ratio, ratio_change_5d)."""
    try:
        from src.tools.dark_pool import get_dark_pool_activity

        current = get_dark_pool_activity(ticker, datetime.now().strftime("%Y-%m-%d"), lookback_days=1)
        prev = get_dark_pool_activity(ticker, datetime.now().strftime("%Y-%m-%d"), lookback_days=lookback_days)

        current_ratio = current.get("dark_pool_pct", 0.38) if current else 0.38
        prev_ratio = prev.get("dark_pool_pct", 0.38) if prev else 0.38
        change = current_ratio - prev_ratio
        return current_ratio, change

    except Exception:
        return 0.38, 0.0  # market average as default


# ---------------------------------------------------------------------------
# Signal classification
# ---------------------------------------------------------------------------

def _classify_options_flow(snap: dict) -> tuple[str, int, str]:
    """Return (signal, confidence, reasoning) from aggregated options metrics."""
    pcr_z = snap.get("pcr_zscore", 0.0)
    gex = snap.get("gex", 0.0)
    dp_ratio = snap.get("dark_pool_ratio", 0.38)
    dp_change = snap.get("dp_ratio_change_5d", 0.0)
    sweeps = snap.get("sweep_count_1h", 0)
    unusual = snap.get("unusual_activity_score", 0.0)

    score = 0.0
    reasons = []

    # PCR z-score: > 2 = extreme hedging → contrarian bullish
    if pcr_z > 2.0:
        score += 0.4
        reasons.append(f"PCR z={pcr_z:.1f}: extreme hedging → contrarian bullish")
    elif pcr_z < -2.0:
        score -= 0.4
        reasons.append(f"PCR z={pcr_z:.1f}: extreme complacency → contrarian bearish")

    # GEX: positive = call walls (suppresses volatility upward), negative = put pressure
    if gex > 0:
        score += 0.1
        reasons.append(f"GEX positive (${gex/1e9:.1f}B): dealer long gamma")
    elif gex < 0:
        score -= 0.1
        reasons.append(f"GEX negative (${gex/1e9:.1f}B): dealer short gamma")

    # Dark pool: high ratio = institutional accumulation
    if dp_ratio > 0.50:
        score += 0.3
        reasons.append(f"DP ratio {dp_ratio:.1%}: institutional accumulation")
    elif dp_ratio < 0.20:
        score -= 0.2
        reasons.append(f"DP ratio {dp_ratio:.1%}: retail-dominated")

    if dp_change > 0.05:
        score += 0.2
        reasons.append(f"DP ratio +{dp_change:.1%} 5d: accelerating accumulation")
    elif dp_change < -0.05:
        score -= 0.2
        reasons.append(f"DP ratio {dp_change:.1%} 5d: distribution")

    # Sweep orders
    if sweeps >= 3:
        score += 0.2 * min(sweeps / 5, 1.0)
        reasons.append(f"{sweeps} sweep orders in 1h")

    # Unusual activity
    if unusual > 0.5:
        score += 0.2
        reasons.append(f"Unusual options activity score: {unusual:.2f}")

    score = max(-1.0, min(1.0, score))

    if score >= 0.25:
        signal = "bullish"
        confidence = min(90, int(50 + score * 100))
    elif score <= -0.25:
        signal = "bearish"
        confidence = min(90, int(50 + abs(score) * 100))
    else:
        signal = "neutral"
        confidence = 35

    return signal, confidence, "; ".join(reasons) or "No significant options signal"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_options_flow(
    ticker: str,
    spot_price: float = 0.0,
    date: Optional[str] = None,
) -> OptionsFlowSnapshot:
    """Fetch and aggregate options flow signals for a ticker."""
    date = date or datetime.now().strftime("%Y-%m-%d")
    uw_key = os.environ.get("UNUSUAL_WHALES_API_KEY", "")
    poly_key = os.environ.get("POLYGON_API_KEY", "")

    # Collect raw data
    uw_data = _fetch_uw_options(ticker, uw_key) if uw_key else {}
    poly_data = _fetch_polygon_options_pcr(ticker, poly_key, spot_price) if poly_key and spot_price > 0 else {}

    # Merge: UW takes priority for flow data, Polygon for PCR/GEX
    pcr_volume = uw_data.get("pcr_volume") or poly_data.get("pcr_volume", 1.0)
    pcr_oi     = poly_data.get("pcr_oi", pcr_volume)
    gex        = poly_data.get("gex", 0.0)

    pcr_zscore = _compute_pcr_zscore(ticker, pcr_volume, poly_key) if poly_key else 0.0
    dp_ratio, dp_change = _get_dark_pool_ratio(ticker)

    gex_level = "positive" if gex > 1e8 else ("negative" if gex < -1e8 else "near_zero")

    snap_dict = {
        "gex": gex,
        "pcr_zscore": pcr_zscore,
        "dark_pool_ratio": dp_ratio,
        "dp_ratio_change_5d": dp_change,
        "sweep_count_1h": uw_data.get("sweep_count_1h", 0),
        "block_trade_count": uw_data.get("block_trade_count", 0),
        "unusual_activity_score": uw_data.get("unusual_activity_score", 0.0),
    }
    signal, confidence, reasoning = _classify_options_flow(snap_dict)

    return OptionsFlowSnapshot(
        ticker=ticker,
        date=date,
        gex=gex,
        gex_level=gex_level,
        pcr_volume=pcr_volume,
        pcr_oi=pcr_oi,
        pcr_zscore=pcr_zscore,
        dark_pool_ratio=dp_ratio,
        dp_ratio_change_5d=dp_change,
        sweep_count_1h=uw_data.get("sweep_count_1h", 0),
        block_trade_count=uw_data.get("block_trade_count", 0),
        unusual_activity_score=uw_data.get("unusual_activity_score", 0.0),
        signal=signal,
        confidence=confidence,
        reasoning=reasoning,
    )
