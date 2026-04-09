"""
Ross Cameron Gap & Go — Layer 2 Strategy Module

Conditions:
  1. Today's open > yesterday's close by ≥ 3% (gap up) or ≤ -3% (gap down)
  2. Time is within 90 minutes of market open (9:30-11:00 ET)
  3. First 5-minute candle establishes direction
  4. Volume on the first candle ≥ 1.5× average 5-min volume

Entry:
  Long:  break above first-5min candle high + $0.05 (or 0.1%)
  Short: break below first-5min candle low  - $0.05

Stop:
  Long:  below first-5min candle low  (or VWAP if tighter)
  Short: above first-5min candle high (or VWAP if tighter)

Targets (Ross Cameron risk/reward):
  Target1: 2:1 risk/reward
  Target2: 3:1 risk/reward

Confidence:
  High (80): gap ≥ 5% + volume ≥ 2× avg
  Medium (60): gap 3-5% + volume ≥ 1.5× avg
  Low (40): gap 3-5% + below volume threshold
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from src.tools.polygon_intraday import get_agg_bars

logger = logging.getLogger(__name__)

_ET = ZoneInfo("America/New_York")
_GAP_MIN_PCT = 3.0       # minimum gap % to qualify
_VOLUME_MULT_MIN = 1.5   # minimum volume multiplier for first candle
_STOP_BUFFER = 0.001     # 0.1% buffer beyond candle low/high for stop


def check_gap(state: dict, api_key: str) -> dict:
    """
    Check if a valid Gap & Go setup exists.
    Returns {"valid": bool, "gap_pct": float, "direction": str}
    """
    ticker = state.get("ticker", "")
    end_date = state.get("current_date", datetime.now().strftime("%Y-%m-%d"))

    try:
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        start = (end_dt - timedelta(days=4)).strftime("%Y-%m-%d")

        df_daily = get_agg_bars(ticker, 1, "day", start, end_date, api_key=api_key)
        if df_daily is None or len(df_daily) < 2:
            return {"valid": False, "gap_pct": 0.0, "direction": "none"}

        prev_close = float(df_daily["close"].iloc[-2])
        today_open = float(df_daily["open"].iloc[-1])

        gap_pct = (today_open - prev_close) / prev_close * 100

        if gap_pct >= _GAP_MIN_PCT:
            return {"valid": True, "gap_pct": round(gap_pct, 2), "direction": "long", "prev_close": prev_close, "today_open": today_open}
        if gap_pct <= -_GAP_MIN_PCT:
            return {"valid": True, "gap_pct": round(gap_pct, 2), "direction": "short", "prev_close": prev_close, "today_open": today_open}

        return {"valid": False, "gap_pct": round(gap_pct, 2), "direction": "none"}

    except Exception as e:
        logger.debug("Gap check failed: %s", e)
        return {"valid": False, "gap_pct": 0.0, "direction": "none"}


def compute(state: dict, api_key: str) -> dict:
    """Compute Gap & Go strategy parameters."""
    ticker = state.get("ticker", "")
    end_date = state.get("current_date", datetime.now().strftime("%Y-%m-%d"))
    microstructure = state.get("swarm_reports", {}).get("microstructure", {}).get("data", {})

    try:
        gap_info = check_gap(state, api_key)
        if not gap_info["valid"]:
            return {"strategy_confidence": 0, "rationale": f"No gap found (gap={gap_info['gap_pct']:.1f}%)"}

        gap_pct = abs(gap_info["gap_pct"])
        direction = gap_info["direction"]

        # ── First 5-minute candle ─────────────────────────────────────────────
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        start_5m = (end_dt - timedelta(days=2)).strftime("%Y-%m-%d")
        df_5m = get_agg_bars(ticker, 5, "minute", start_5m, end_date, api_key=api_key)

        if df_5m is None or df_5m.empty:
            return {"strategy_confidence": 0, "rationale": "No 5-min data available"}

        # Filter to today's first candle (09:30 ET)
        df_et = df_5m.copy()
        df_et.index = df_et.index.tz_convert(_ET)
        today = end_dt.date()
        first_candle_time = datetime(today.year, today.month, today.day, 9, 30, tzinfo=_ET)
        first_candle = df_et[df_et.index >= first_candle_time].head(1)

        if first_candle.empty:
            # Fall back to most recent candle
            first_candle = df_5m.tail(1)

        candle_high = float(first_candle["high"].iloc[0])
        candle_low  = float(first_candle["low"].iloc[0])
        candle_vol  = float(first_candle["volume"].iloc[0])

        # Average 5-min volume (last 10 days of 5-min data as proxy)
        avg_5m_vol = float(df_5m["volume"].mean()) if len(df_5m) > 5 else candle_vol
        vol_ratio = candle_vol / avg_5m_vol if avg_5m_vol > 0 else 1.0

        # Volume check
        volume_qualifies = vol_ratio >= _VOLUME_MULT_MIN

        # ── Entry / stop / target ─────────────────────────────────────────────
        vwap = microstructure.get("vwap", 0.0) or 0.0

        if direction == "long":
            entry = round(candle_high * (1 + _STOP_BUFFER), 4)
            stop_candle = round(candle_low * (1 - _STOP_BUFFER), 4)
            stop = max(stop_candle, round(vwap * 0.998, 4)) if vwap else stop_candle
        else:
            entry = round(candle_low * (1 - _STOP_BUFFER), 4)
            stop_candle = round(candle_high * (1 + _STOP_BUFFER), 4)
            stop = min(stop_candle, round(vwap * 1.002, 4)) if vwap else stop_candle

        risk = abs(entry - stop)
        target1 = round(entry + (risk * 2.0 * (1 if direction == "long" else -1)), 4)
        target2 = round(entry + (risk * 3.0 * (1 if direction == "long" else -1)), 4)

        # ── Confidence ───────────────────────────────────────────────────────
        if gap_pct >= 5.0 and volume_qualifies and vol_ratio >= 2.0:
            confidence, quality = 85, "A"
        elif gap_pct >= 3.0 and volume_qualifies:
            confidence, quality = 65, "B"
        elif gap_pct >= 3.0:
            confidence, quality = 45, "C"
        else:
            return {"strategy_confidence": 0, "rationale": "Gap below minimum threshold"}

        rationale = (
            f"Gap&Go {quality}: {gap_info['gap_pct']:+.1f}% gap, "
            f"volume {vol_ratio:.1f}× avg. Entry {'above' if direction == 'long' else 'below'} "
            f"first-candle {'high' if direction == 'long' else 'low'} ${entry:.2f}"
        )

        return {
            "entry": entry,
            "stop": stop,
            "target1": target1,
            "target2": target2,
            "strategy_confidence": confidence,
            "setup_quality": quality,
            "rationale": rationale,
            "direction": direction,
            "gap_pct": gap_info["gap_pct"],
            "volume_ratio": round(vol_ratio, 2),
        }

    except Exception as e:
        logger.error("Gap & Go strategy error: %s", e)
        return {"strategy_confidence": 0, "rationale": f"Error: {e}"}
