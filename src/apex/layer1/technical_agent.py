"""
Layer 1 — Technical Architect Agent

Multi-timeframe technical analysis. Pure computation, no LLM.

Timeframe hierarchy (as per spec):
  Daily   → defines the dominant trend direction (macro bias)
  4H      → intermediate structure and key levels
  1H      → momentum and entry zone
  15min   → execution timing and current price action

Signal logic:
  - All 4 timeframes aligned → high-confidence signal (confidence 75-90)
  - 3/4 aligned → medium confidence (55-70)
  - Daily aligned, lower TFs mixed → neutral with direction bias
  - Daily against lower TFs → neutral (wait for alignment)

Output:
  {
    "signal":           "bullish" | "bearish" | "neutral"
    "confidence":       int 0-100
    "key_observations": list[str]
    "data": {
      "timeframes": {
        "daily":  { trend, rsi, macd_hist, close_vs_ema20, close_vs_ema50 }
        "4h":     { trend, rsi, macd_hist }
        "1h":     { trend, rsi, macd_hist }
        "15min":  { trend, rsi, macd_hist, bollinger_pct_b }
      }
      "atr_daily":       float
      "support":         float
      "resistance":      float
      "entry_zone":      [float, float]
      "aligned_count":   int  (how many TFs agree with daily)
    }
  }
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import Optional

from src.tools.polygon_intraday import get_agg_bars
from src.tools.technical_indicators import (
    classify_trend,
    compute_atr,
    compute_bollinger,
    compute_ema,
    compute_macd,
    compute_rsi,
    get_support_resistance,
)

logger = logging.getLogger(__name__)

# Bars needed per timeframe (more = better accuracy)
_TF_CONFIG = {
    "daily": {"multiplier": 1, "timespan": "day",    "bars_needed": 60, "days_back": 90},
    "4h":    {"multiplier": 4, "timespan": "hour",   "bars_needed": 60, "days_back": 30},
    "1h":    {"multiplier": 1, "timespan": "hour",   "bars_needed": 60, "days_back": 10},
    "15min": {"multiplier": 15, "timespan": "minute", "bars_needed": 80, "days_back": 5},
}


def _analyze_timeframe(df, name: str) -> dict:
    """Compute technical signals for one timeframe DataFrame."""
    if df is None or df.empty or len(df) < 10:
        return {"trend": "sideways", "rsi": 50.0, "macd_hist": 0.0, "error": "insufficient data"}

    close = df["close"]
    trend = classify_trend(close)
    rsi = compute_rsi(close)
    macd = compute_macd(close)
    result = {
        "trend": trend,
        "rsi": round(rsi, 1),
        "macd_hist": macd["histogram"],
        "close": round(float(close.iloc[-1]), 4),
    }

    if name == "daily":
        ema20 = compute_ema(close, 20).iloc[-1]
        ema50 = compute_ema(close, 50).iloc[-1]
        result["close_vs_ema20"] = round((float(close.iloc[-1]) / float(ema20) - 1) * 100, 2)
        result["close_vs_ema50"] = round((float(close.iloc[-1]) / float(ema50) - 1) * 100, 2)

    if name == "15min":
        bb = compute_bollinger(close)
        result["bollinger_pct_b"] = bb["pct_b"]

    return result


def _tf_signal(tf_data: dict) -> str:
    """Convert a timeframe analysis dict to a directional signal string."""
    trend = tf_data.get("trend", "sideways")
    rsi = tf_data.get("rsi", 50.0)
    macd_hist = tf_data.get("macd_hist", 0.0)

    bull_pts = 0
    bear_pts = 0

    if trend == "uptrend":
        bull_pts += 2
    elif trend == "downtrend":
        bear_pts += 2

    if rsi > 55:
        bull_pts += 1
    elif rsi < 45:
        bear_pts += 1

    if macd_hist > 0:
        bull_pts += 1
    elif macd_hist < 0:
        bear_pts += 1

    net = bull_pts - bear_pts
    if net >= 2:
        return "bullish"
    if net <= -2:
        return "bearish"
    return "neutral"


async def run(state: dict) -> dict:
    ticker = state.get("ticker", "")
    end_date = state.get("current_date", datetime.now().strftime("%Y-%m-%d"))
    api_keys = state.get("api_keys") or {}
    api_key = api_keys.get("POLYGON_API_KEY") or os.environ.get("POLYGON_API_KEY", "")

    report = _run_technical(ticker, end_date, api_key)
    return {"swarm_reports": {"technical": report}}


def _run_technical(ticker: str, end_date: str, api_key: str) -> dict:
    try:
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        timeframe_data: dict[str, dict] = {}

        for tf_name, cfg in _TF_CONFIG.items():
            start = (end_dt - timedelta(days=cfg["days_back"])).strftime("%Y-%m-%d")
            df = get_agg_bars(ticker, cfg["multiplier"], cfg["timespan"], start, end_date, api_key=api_key)
            timeframe_data[tf_name] = _analyze_timeframe(df, tf_name)
            # Cache daily df for ATR/S-R
            if tf_name == "daily":
                _daily_df_ref = df

        # ── Dominant trend from daily ──────────────────────────────────────────
        daily = timeframe_data["daily"]
        daily_signal = _tf_signal(daily)
        aligned_count = sum(
            1 for tf in ["4h", "1h", "15min"]
            if _tf_signal(timeframe_data.get(tf, {})) == daily_signal
        )

        # ── ATR and support/resistance (daily) ────────────────────────────────
        atr_daily = 0.0
        support, resistance = 0.0, 0.0
        try:
            start_daily = (end_dt - timedelta(days=90)).strftime("%Y-%m-%d")
            df_daily = get_agg_bars(ticker, 1, "day", start_daily, end_date, api_key=api_key)
            if not df_daily.empty:
                atr_daily = compute_atr(df_daily)
                sr = get_support_resistance(df_daily)
                support, resistance = sr["support"], sr["resistance"]
        except Exception:
            pass

        # Entry zone: based on current price ± ATR
        current_price = float(timeframe_data["15min"].get("close", 0) or 0)
        entry_zone = [
            round(current_price - atr_daily * 0.5, 4),
            round(current_price + atr_daily * 0.5, 4),
        ] if current_price and atr_daily else [0.0, 0.0]

        # ── Confidence based on alignment ─────────────────────────────────────
        if daily_signal == "neutral":
            signal, confidence = "neutral", 30
        elif aligned_count == 3:
            signal, confidence = daily_signal, 85
        elif aligned_count == 2:
            signal, confidence = daily_signal, 68
        elif aligned_count == 1:
            signal, confidence = daily_signal, 52
        else:
            signal, confidence = "neutral", 30

        # ── Observations ──────────────────────────────────────────────────────
        observations = []
        daily_rsi = daily.get("rsi", 50)
        observations.append(f"Daily: {daily.get('trend')} | RSI={daily_rsi:.0f}")

        if daily.get("close_vs_ema50") is not None:
            observations.append(f"Price {daily['close_vs_ema50']:+.1f}% vs EMA50 (daily)")

        tf_15 = timeframe_data.get("15min", {})
        if tf_15.get("bollinger_pct_b") is not None:
            bb = tf_15["bollinger_pct_b"]
            observations.append(f"15min Bollinger %B = {bb:.2f} ({'overbought' if bb > 0.8 else 'oversold' if bb < 0.2 else 'mid-band'})")

        observations.append(f"Timeframe alignment: {aligned_count}/3 agree with daily {daily_signal}")

        return {
            "signal": signal,
            "confidence": confidence,
            "key_observations": observations[:4],
            "data": {
                "timeframes": timeframe_data,
                "atr_daily": atr_daily,
                "support": support,
                "resistance": resistance,
                "entry_zone": entry_zone,
                "aligned_count": aligned_count,
            },
        }

    except Exception as e:
        logger.error("Technical agent error: %s", e)
        return {"signal": "neutral", "confidence": 0, "key_observations": [f"Error: {e}"], "data": {}}
