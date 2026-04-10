"""
Layer 1 — Microstructure Agent  (MOST IMPORTANT for intraday)

Updates every 1-2 minutes during live runs via APScheduler (future).
For graph runs, uses the freshest available 1-minute data from Polygon.

Computes:
  - Session VWAP and current price deviation from VWAP
  - Volume Profile: Point of Control (POC), Value Area High/Low
  - Volume trend: current 30-min window vs rolling average
  - Price vs key microstructure levels (POC, VWAP, VAH, VAL)

Signal logic (microstructure is authoritative for intraday entry timing):
  - Price above VWAP AND above POC AND volume expanding  → bullish
  - Price below VWAP AND below POC AND volume expanding  → bearish
  - Price at VWAP (±0.3%) AND volume contracting        → neutral
  - VWAP deviation > 2%                                  → mean-reversion signal

Output:
  {
    "signal":           "bullish" | "bearish" | "neutral"
    "confidence":       int 0-100
    "key_observations": list[str]
    "data": {
      "current_price":    float
      "vwap":             float
      "vwap_deviation_pct": float  (negative = below VWAP)
      "poc":              float
      "value_area_high":  float
      "value_area_low":   float
      "volume_ratio":     float  (current 30min vol / avg 30min vol)
      "volume_expanding": bool
      "price_vs_poc":     "above" | "below" | "at"
    }
  }
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from src.tools.polygon_intraday import get_agg_bars
from src.tools.technical_indicators import compute_vwap, compute_volume_profile

# Gap 5D: pull in L2 microstructure signal (order book + volume profile)
try:
    from src.data.microstructure.signals import get_microstructure_signal as _get_micro_signal
    _MICRO_SIGNALS_AVAILABLE = True
except ImportError:
    _MICRO_SIGNALS_AVAILABLE = False

logger = logging.getLogger(__name__)

_ET = ZoneInfo("America/New_York")
_VWAP_DEVIATION_MEAN_REVERT = 2.0   # % — beyond this, expect mean reversion
_VOLUME_EXPANSION_RATIO = 1.25      # current 30min vol > 1.25x avg → expanding


async def run(state: dict) -> dict:
    ticker = state.get("ticker", "")
    end_date = state.get("current_date", datetime.now().strftime("%Y-%m-%d"))
    api_keys = state.get("api_keys") or {}
    api_key = api_keys.get("POLYGON_API_KEY") or os.environ.get("POLYGON_API_KEY", "")

    report = _run_microstructure(ticker, end_date, api_key)

    # Gap 5D: enrich with L2 microstructure signal (key_levels for strategy_selector)
    if _MICRO_SIGNALS_AVAILABLE:
        try:
            spot = report.get("data", {}).get("current_price", 0.0)
            micro_sig = _get_micro_signal(ticker, spot_price=spot,
                                          session_date=end_date, api_key=api_key)
            if micro_sig:
                report["key_levels"] = micro_sig.key_levels
                # Blend L2 confidence into the report (take the stronger signal)
                if micro_sig.confidence > report.get("confidence", 0):
                    report["signal"] = micro_sig.direction
                    report["confidence"] = micro_sig.confidence
        except Exception as exc:
            logger.warning("L2 microstructure enrichment failed for %s: %s", ticker, exc)

    return {"swarm_reports": {"microstructure": report}}


def _run_microstructure(ticker: str, end_date: str, api_key: str) -> dict:
    try:
        # Fetch last 2 trading days of 1-minute data
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        start_str = (end_dt - timedelta(days=3)).strftime("%Y-%m-%d")

        df = get_agg_bars(ticker, 1, "minute", start_str, end_date, api_key=api_key)
        if df is None or df.empty:
            return _no_data_report(ticker)

        # ── Filter to today's session only (09:30-16:00 ET) ──────────────────
        # df.index is UTC timestamps
        df_et = df.copy()
        df_et.index = df_et.index.tz_convert(_ET)

        today_et = end_dt.date()
        session_start = datetime(today_et.year, today_et.month, today_et.day, 9, 30, tzinfo=_ET)
        session_end   = datetime(today_et.year, today_et.month, today_et.day, 16, 0, tzinfo=_ET)

        session_df = df_et[(df_et.index >= session_start) & (df_et.index < session_end)]

        # If today's session has no data (e.g. weekend/holiday), use last full day
        if len(session_df) < 10:
            # Fall back to all available recent data
            session_df = df_et.tail(390)  # ~1 full session of 1-min bars

        if session_df.empty:
            return _no_data_report(ticker)

        # ── VWAP (session) ────────────────────────────────────────────────────
        vwap = compute_vwap(session_df)
        current_price = float(session_df["close"].iloc[-1])
        vwap_dev_pct = round((current_price - vwap) / vwap * 100, 3) if vwap else 0.0

        # ── Volume Profile ────────────────────────────────────────────────────
        vp = compute_volume_profile(session_df, bins=30)
        poc = vp["poc"]
        vah = vp["value_area_high"]
        val = vp["value_area_low"]

        # ── Volume trend ─────────────────────────────────────────────────────
        # Compare last 30 bars vs rolling avg of 30-bar windows
        vol_series = session_df["volume"]
        recent_vol = float(vol_series.tail(30).sum())
        avg_30_vol = float(vol_series.rolling(30).sum().dropna().mean()) if len(vol_series) >= 60 else recent_vol
        vol_ratio = round(recent_vol / avg_30_vol, 3) if avg_30_vol > 0 else 1.0
        vol_expanding = vol_ratio >= _VOLUME_EXPANSION_RATIO

        # Price vs POC
        poc_band = poc * 0.002  # 0.2% band
        if current_price > poc + poc_band:
            price_vs_poc = "above"
        elif current_price < poc - poc_band:
            price_vs_poc = "below"
        else:
            price_vs_poc = "at"

        # ── Signal logic ─────────────────────────────────────────────────────
        observations = []
        signal, confidence = _classify_microstructure(
            current_price, vwap, vwap_dev_pct, poc, vah, val,
            price_vs_poc, vol_ratio, vol_expanding, observations,
        )

        return {
            "signal": signal,
            "confidence": confidence,
            "key_observations": observations[:4],
            "data": {
                "current_price": round(current_price, 4),
                "vwap": round(vwap, 4),
                "vwap_deviation_pct": vwap_dev_pct,
                "poc": round(poc, 4),
                "value_area_high": round(vah, 4),
                "value_area_low": round(val, 4),
                "volume_ratio": vol_ratio,
                "volume_expanding": vol_expanding,
                "price_vs_poc": price_vs_poc,
                "session_bars": len(session_df),
            },
        }

    except Exception as e:
        logger.error("Microstructure agent error: %s", e)
        return {"signal": "neutral", "confidence": 0, "key_observations": [f"Error: {e}"], "data": {}}


def _classify_microstructure(
    price, vwap, vwap_dev, poc, vah, val,
    price_vs_poc, vol_ratio, vol_expanding, observations,
) -> tuple[str, int]:
    """
    Core microstructure signal logic.
    Highest confidence: price, VWAP, POC, and volume all agree.
    """
    bull_pts = 0
    bear_pts = 0

    # Mean reversion override (extreme VWAP deviation)
    if abs(vwap_dev) > _VWAP_DEVIATION_MEAN_REVERT:
        direction = "below" if vwap_dev < 0 else "above"
        observations.append(f"VWAP deviation {vwap_dev:+.1f}% — mean reversion zone")
        revert_signal = "bullish" if vwap_dev < 0 else "bearish"
        return revert_signal, 60

    # VWAP position
    if price > vwap:
        bull_pts += 1
        observations.append(f"Price {vwap_dev:+.1f}% above VWAP ({vwap:.2f})")
    elif price < vwap:
        bear_pts += 1
        observations.append(f"Price {vwap_dev:+.1f}% below VWAP ({vwap:.2f})")
    else:
        observations.append(f"Price at VWAP ({vwap:.2f})")

    # POC position
    if price_vs_poc == "above":
        bull_pts += 1
        observations.append(f"Price above POC ({poc:.2f}) — buyers in control")
    elif price_vs_poc == "below":
        bear_pts += 1
        observations.append(f"Price below POC ({poc:.2f}) — sellers in control")

    # Volume
    if vol_expanding:
        observations.append(f"Volume expanding: {vol_ratio:.2f}x avg 30min")
        # Expanding volume confirms direction
        if bull_pts > bear_pts:
            bull_pts += 1
        elif bear_pts > bull_pts:
            bear_pts += 1
    else:
        observations.append(f"Volume contracting: {vol_ratio:.2f}x avg — low conviction")

    # Value Area position
    if price > vah:
        bull_pts += 1  # above VAH — breakout
    elif price < val:
        bear_pts += 1  # below VAL — breakdown

    net = bull_pts - bear_pts
    if net >= 3:
        return "bullish", min(55 + net * 8, 90)
    if net <= -3:
        return "bearish", min(55 + abs(net) * 8, 90)
    if net == 2:
        return "bullish", 62
    if net == -2:
        return "bearish", 62
    return "neutral", 30


def _no_data_report(ticker: str) -> dict:
    return {
        "signal": "neutral",
        "confidence": 0,
        "key_observations": [f"No intraday data available for {ticker}"],
        "data": {"session_bars": 0},
    }
