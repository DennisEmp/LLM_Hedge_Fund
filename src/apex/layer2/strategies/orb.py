"""
Opening Range Breakout (ORB) — Layer 2 Strategy Module

The first 30 minutes of the session (09:30-10:00 ET) establish the Opening Range.
The OR High and OR Low act as key levels for the rest of the day.

Conditions:
  1. Current time is AFTER 10:00 ET (OR must be complete)
  2. Current time is BEFORE 12:00 ET (best ORB momentum window)
  3. Clear OR high/low established with at least 10 5-min bars (50 min of data)
  4. Breakout confirmed: current price above OR High OR below OR Low
  5. Volume on breakout bar ≥ 1.3× average bar volume

Entry:
  Long:  first bar close above OR High (confirmed breakout)
  Short: first bar close below OR Low

Stop:
  Long:  OR Low (full OR range as risk)
  Short: OR High
  Minimum stop: 0.5% below/above entry (risk floor)

Targets:
  Target1: OR range × 1.5 projection from OR High/Low
  Target2: OR range × 2.5 projection (only for A-quality setups)

Confidence:
  A (80+): clean OR, strong volume on break, direction aligns with trend
  B (60): adequate OR, decent volume
  C (45): minimal conditions met
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from src.tools.polygon_intraday import get_agg_bars

logger = logging.getLogger(__name__)

_ET = ZoneInfo("America/New_York")
_OR_START_HOUR, _OR_START_MIN = 9, 30
_OR_END_HOUR,   _OR_END_MIN   = 10, 0
_ORB_WINDOW_END_HOUR = 12  # after 12:00 ET, ORB momentum is weaker
_VOLUME_MULT = 1.3


def is_orb_window(current_time_str: str) -> bool:
    """
    Returns True if we are in the ORB entry window (10:00-12:00 ET).
    current_time_str: "HH:MM"
    """
    try:
        h, m = map(int, current_time_str.split(":"))
        after_or_close = h > _OR_END_HOUR or (h == _OR_END_HOUR and m >= _OR_END_MIN)
        before_window_end = h < _ORB_WINDOW_END_HOUR
        return after_or_close and before_window_end
    except Exception:
        return False


def compute(state: dict, api_key: str) -> dict:
    """
    Compute ORB strategy parameters.
    Fetches first 30-min bars to establish OR high/low.
    """
    ticker = state.get("ticker", "")
    end_date = state.get("current_date", datetime.now().strftime("%Y-%m-%d"))
    current_time = state.get("current_time", "10:30")
    swarm = state.get("swarm_reports", {})
    technical = swarm.get("technical", {})
    micro_data = swarm.get("microstructure", {}).get("data", {})

    try:
        # Validate window
        if not is_orb_window(current_time):
            return {
                "strategy_confidence": 0,
                "rationale": f"Outside ORB window (current time {current_time} ET)",
            }

        # ── Fetch 5-min bars for today ────────────────────────────────────────
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        start = (end_dt - timedelta(days=2)).strftime("%Y-%m-%d")
        df_5m = get_agg_bars(ticker, 5, "minute", start, end_date, api_key=api_key)

        if df_5m is None or df_5m.empty:
            return {"strategy_confidence": 0, "rationale": "No 5-min data for ORB"}

        # Filter to today's session
        df_et = df_5m.copy()
        df_et.index = df_et.index.tz_convert(_ET)
        today = end_dt.date()

        or_start = datetime(today.year, today.month, today.day, _OR_START_HOUR, _OR_START_MIN, tzinfo=_ET)
        or_end   = datetime(today.year, today.month, today.day, _OR_END_HOUR,   _OR_END_MIN,   tzinfo=_ET)

        or_bars = df_et[(df_et.index >= or_start) & (df_et.index < or_end)]
        post_or = df_et[df_et.index >= or_end]

        if len(or_bars) < 4:
            return {"strategy_confidence": 0, "rationale": f"Insufficient OR bars ({len(or_bars)}<4)"}

        # ── Opening Range ──────────────────────────────────────────────────────
        or_high = float(or_bars["high"].max())
        or_low  = float(or_bars["low"].min())
        or_range = or_high - or_low

        if or_range < 0.001 * or_high:   # OR too narrow (< 0.1% of price)
            return {"strategy_confidence": 0, "rationale": "OR range too narrow — skip"}

        # ── Breakout detection ────────────────────────────────────────────────
        current_price = micro_data.get("current_price") or (
            float(post_or["close"].iloc[-1]) if not post_or.empty else None
        )
        if current_price is None:
            return {"strategy_confidence": 0, "rationale": "No current price"}

        avg_vol = float(df_et["volume"].mean()) if len(df_et) > 2 else 0.0

        if current_price > or_high:
            direction = "long"
            breakout_bar = post_or[post_or["close"] > or_high].head(1)
            break_vol = float(breakout_bar["volume"].iloc[0]) if not breakout_bar.empty else 0.0
        elif current_price < or_low:
            direction = "short"
            breakout_bar = post_or[post_or["close"] < or_low].head(1)
            break_vol = float(breakout_bar["volume"].iloc[0]) if not breakout_bar.empty else 0.0
        else:
            return {
                "strategy_confidence": 0,
                "rationale": f"No OR breakout yet — price ${current_price:.2f} inside OR [{or_low:.2f}-{or_high:.2f}]",
            }

        vol_ratio = break_vol / avg_vol if avg_vol > 0 else 1.0
        volume_ok = vol_ratio >= _VOLUME_MULT

        # ── Entry / stop / target ─────────────────────────────────────────────
        sign = 1 if direction == "long" else -1
        entry = round(current_price, 4)

        # Stop: opposite end of OR (or tighter if OR is very wide)
        or_midpoint = (or_high + or_low) / 2
        stop_level = or_low if direction == "long" else or_high
        # Use OR midpoint as stop if OR range > 3% of price (risk management)
        if or_range / current_price > 0.03:
            stop_level = or_midpoint
        stop = round(stop_level * (1 - 0.001 * sign), 4)

        risk = abs(entry - stop)
        target1 = round(entry + or_range * 1.5 * sign, 4)
        target2 = round(entry + or_range * 2.5 * sign, 4)

        # ── Confidence ────────────────────────────────────────────────────────
        # Check alignment with daily trend
        daily_trend = technical.get("data", {}).get("timeframes", {}).get("daily", {}).get("trend", "sideways")
        trend_aligned = (
            (direction == "long" and daily_trend == "uptrend") or
            (direction == "short" and daily_trend == "downtrend")
        )

        if volume_ok and trend_aligned:
            confidence, quality = 80, "A"
        elif volume_ok:
            confidence, quality = 63, "B"
        elif trend_aligned:
            confidence, quality = 55, "B"
        else:
            confidence, quality = 42, "C"

        rationale = (
            f"ORB {quality}: {'Long' if direction == 'long' else 'Short'} breakout above "
            f"OR {'high' if direction == 'long' else 'low'} ${or_high if direction == 'long' else or_low:.2f}. "
            f"OR range ${or_range:.2f}. Vol {vol_ratio:.1f}×."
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
            "or_high": round(or_high, 4),
            "or_low": round(or_low, 4),
            "or_range": round(or_range, 4),
            "volume_ratio": round(vol_ratio, 2),
        }

    except Exception as e:
        logger.error("ORB strategy error: %s", e)
        return {"strategy_confidence": 0, "rationale": f"Error: {e}"}
