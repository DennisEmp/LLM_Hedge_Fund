"""
Layer 1 — Options Flow Agent

Analyses options market activity and dark pool flow as proxies for
institutional directional conviction.

Data sources:
  1. Dark pool (already implemented in src/tools/dark_pool.py)
     Unusual Whales → Polygon TRF fallback
  2. Polygon options snapshot (best-effort — requires options subscription)
     Computes: net premium flow (calls $ - puts $), put/call volume ratio
  3. GEX proxy (gamma exposure estimate from options snapshot if available)

Output:
  {
    "signal":           "bullish" | "bearish" | "neutral"
    "confidence":       int 0-100
    "key_observations": list[str]
    "data": {
      "dark_pool_signal":     "bullish" | "bearish" | "neutral"
      "dark_pool_pct":        float | None
      "options_available":    bool
      "call_put_ratio":       float | None  (> 1 = more calls = bullish)
      "net_premium_flow":     float | None  (positive = call premium dominates)
      "gex_sign":             "positive" | "negative" | "unknown"
    }
  }
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import Optional

from src.tools.dark_pool import get_dark_pool_activity
from src.tools.polygon_intraday import _get, _key

logger = logging.getLogger(__name__)


def _options_snapshot(ticker: str, api_key: str) -> Optional[dict]:
    """
    Attempt to fetch Polygon options snapshot for the ticker.
    Returns aggregated metrics or None if unavailable/not subscribed.
    """
    try:
        # Polygon v3 options snapshot: /v3/snapshot/options/{underlyingAsset}
        data = _get(
            f"/v3/snapshot/options/{ticker}",
            {"limit": 250, "sort": "expiration_date"},
            api_key,
        )
        results = data.get("results") or []
        if not results:
            return None

        total_call_vol = 0
        total_put_vol = 0
        total_call_premium = 0.0
        total_put_premium = 0.0
        call_oi = 0
        put_oi = 0

        for opt in results:
            details = opt.get("details") or {}
            greeks = opt.get("greeks") or {}
            day = opt.get("day") or {}
            contract_type = details.get("contract_type", "")
            volume = day.get("volume") or 0
            vwap = day.get("vwap") or 0
            oi = opt.get("open_interest") or 0
            premium = volume * vwap * 100  # notional premium

            if contract_type == "call":
                total_call_vol += volume
                total_call_premium += premium
                call_oi += oi
            elif contract_type == "put":
                total_put_vol += volume
                total_put_premium += premium
                put_oi += oi

        total_vol = total_call_vol + total_put_vol
        if total_vol == 0:
            return None

        cp_ratio = total_call_vol / total_put_vol if total_put_vol > 0 else None
        net_premium = total_call_premium - total_put_premium

        # GEX proxy: positive GEX = market makers long gamma (dampening effect)
        #            negative GEX = market makers short gamma (amplifying effect)
        # Simplified: if call OI > put OI → positive GEX proxy
        gex_sign = "positive" if call_oi > put_oi else "negative"

        return {
            "call_put_ratio": round(cp_ratio, 3) if cp_ratio else None,
            "net_premium_flow": round(net_premium, 0),
            "call_volume": total_call_vol,
            "put_volume": total_put_vol,
            "gex_sign": gex_sign,
        }

    except Exception as e:
        logger.debug("Options snapshot failed for %s: %s", ticker, e)
        return None


async def run(state: dict) -> dict:
    ticker = state.get("ticker", "")
    end_date = state.get("current_date", datetime.now().strftime("%Y-%m-%d"))
    api_keys = state.get("api_keys") or {}
    polygon_key = api_keys.get("POLYGON_API_KEY") or os.environ.get("POLYGON_API_KEY", "")
    uw_key = api_keys.get("UNUSUAL_WHALES_API_KEY") or os.environ.get("UNUSUAL_WHALES_API_KEY", "")

    report = _run_options_flow(ticker, end_date, polygon_key, uw_key)
    return {"swarm_reports": {"options_flow": report}}


def _run_options_flow(ticker: str, end_date: str, polygon_key: str, uw_key: str) -> dict:
    try:
        # ── Dark pool ────────────────────────────────────────────────────────
        dp = get_dark_pool_activity(ticker, end_date, lookback_days=3)
        dp_signal = dp.get("signal", "neutral")
        dp_confidence = int(dp.get("confidence", 0))
        dp_pct = dp.get("dark_pool_pct")

        # ── Options flow ─────────────────────────────────────────────────────
        opts = _options_snapshot(ticker, polygon_key)
        options_available = opts is not None
        cp_ratio = opts.get("call_put_ratio") if opts else None
        net_premium = opts.get("net_premium_flow") if opts else None
        gex_sign = opts.get("gex_sign", "unknown") if opts else "unknown"

        # ── Signal aggregation ────────────────────────────────────────────────
        scores = {"bullish": 0, "bearish": 0}
        observations = []

        # Dark pool
        if dp_signal == "bullish":
            scores["bullish"] += 2
            observations.append(f"Dark pool: {dp_pct*100:.0f}% of volume — accumulation signal" if dp_pct else "Dark pool: bullish accumulation")
        elif dp_signal == "bearish":
            scores["bearish"] += 2
            observations.append(f"Dark pool: low DP share — distribution signal")

        # Options flow
        if options_available:
            if cp_ratio is not None:
                if cp_ratio > 1.5:
                    scores["bullish"] += 2
                    observations.append(f"Call/Put volume ratio = {cp_ratio:.2f} — heavy call buying")
                elif cp_ratio < 0.7:
                    scores["bearish"] += 2
                    observations.append(f"Call/Put volume ratio = {cp_ratio:.2f} — heavy put buying")

            if net_premium is not None:
                if net_premium > 500_000:
                    scores["bullish"] += 1
                    observations.append(f"Net call premium: ${net_premium/1e6:.1f}M — bullish flow")
                elif net_premium < -500_000:
                    scores["bearish"] += 1
                    observations.append(f"Net put premium: ${abs(net_premium)/1e6:.1f}M — bearish flow")

            if gex_sign == "negative":
                observations.append("GEX proxy: negative — volatility amplification risk")
        else:
            observations.append("Options data unavailable (dark pool only)")

        net = scores["bullish"] - scores["bearish"]
        if net >= 2:
            signal = "bullish"
            base_conf = dp_confidence if dp_signal == "bullish" else 55
            confidence = min(base_conf + net * 8, 88)
        elif net <= -2:
            signal = "bearish"
            base_conf = dp_confidence if dp_signal == "bearish" else 55
            confidence = min(base_conf + abs(net) * 8, 88)
        else:
            signal = "neutral"
            confidence = 35

        return {
            "signal": signal,
            "confidence": confidence,
            "key_observations": observations[:4],
            "data": {
                "dark_pool_signal": dp_signal,
                "dark_pool_pct": dp_pct,
                "options_available": options_available,
                "call_put_ratio": cp_ratio,
                "net_premium_flow": net_premium,
                "gex_sign": gex_sign,
            },
        }

    except Exception as e:
        logger.error("Options flow agent error: %s", e)
        return {"signal": "neutral", "confidence": 0, "key_observations": [f"Error: {e}"], "data": {}}
