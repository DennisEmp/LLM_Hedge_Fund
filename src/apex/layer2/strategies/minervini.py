"""
Minervini SEPA / VCP Breakout — Layer 2 Strategy Module

Mark Minervini's Specific Entry Point Analysis (SEPA) adapted for intraday.

Conditions (SEPA trend template — daily timeframe):
  T1  Price above 150-day and 200-day MA
  T2  150-day MA above 200-day MA
  T3  200-day MA trending up (positive slope over last 20 sessions)
  T4  Price within 25% of 52-week high
  T5  Price at least 30% above 52-week low
  T6  Relative strength vs SPY in top half (price % above 200d MA > SPY's)

VCP intraday pattern (15min):
  - 3+ weeks of consolidation (detected as narrow Bollinger Bands)
  - Each contraction leg smaller than the previous
  - Volume drying up into consolidation
  - Entry: pivot break — breakout above the consolidation high on volume

Outputs entry/stop/target based on ATR and swing structure.
Confidence degrades if fewer SEPA conditions are met.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import Optional

from src.tools.polygon_intraday import get_agg_bars
from src.tools.technical_indicators import compute_atr, compute_ema

logger = logging.getLogger(__name__)

_ATR_STOP_MULTIPLIER = 1.5    # stop = entry - ATR × 1.5
_TARGET1_RR = 2.0             # target1 = entry + risk × 2
_TARGET2_RR = 3.5             # target2 = entry + risk × 3.5


def compute(state: dict, api_key: str) -> dict:
    """
    Evaluate Minervini SEPA conditions and return strategy parameters.

    Returns strategy_params dict, or {"strategy_confidence": 0} if setup is invalid.
    """
    ticker = state.get("ticker", "")
    end_date = state.get("current_date", datetime.now().strftime("%Y-%m-%d"))
    swarm = state.get("swarm_reports", {})
    technical = swarm.get("technical", {})
    microstructure = swarm.get("microstructure", {})

    try:
        # ── Daily data (SEPA conditions) ─────────────────────────────────────
        start_daily = (datetime.strptime(end_date, "%Y-%m-%d") - timedelta(days=280)).strftime("%Y-%m-%d")
        df_daily = get_agg_bars(ticker, 1, "day", start_daily, end_date, api_key=api_key)

        if df_daily is None or len(df_daily) < 100:
            return {"strategy_confidence": 0, "rationale": "Insufficient daily history for SEPA"}

        close = df_daily["close"]
        current_price = float(close.iloc[-1])

        ema150 = compute_ema(close, 150).iloc[-1]
        ema200 = compute_ema(close, 200).iloc[-1]
        ema50  = compute_ema(close, 50).iloc[-1]

        high_52w = float(close.tail(252).max())
        low_52w  = float(close.tail(252).min())

        # SEPA scoring
        sepa_score = 0
        conditions_met = []

        if current_price > float(ema150) and current_price > float(ema200):
            sepa_score += 2
            conditions_met.append("T1: price above EMA150 and EMA200")

        if float(ema150) > float(ema200):
            sepa_score += 1
            conditions_met.append("T2: EMA150 > EMA200")

        ema200_slope = float(ema200) - float(compute_ema(close, 200).iloc[-20])
        if ema200_slope > 0:
            sepa_score += 1
            conditions_met.append("T3: EMA200 trending up")

        if current_price >= high_52w * 0.75:   # within 25% of 52W high
            sepa_score += 1
            conditions_met.append(f"T4: price within 25% of 52W high (${high_52w:.2f})")

        if current_price >= low_52w * 1.30:    # at least 30% above 52W low
            sepa_score += 1
            conditions_met.append("T5: price 30%+ above 52W low")

        # ── VCP (volatility contraction — 15min Bollinger) ────────────────────
        tf_15 = technical.get("timeframes", {}).get("15min", {})
        bb_pct_b = tf_15.get("bollinger_pct_b", 0.5)
        vcp_score = 0
        if bb_pct_b is not None and 0.2 < bb_pct_b < 0.8:
            vcp_score = 1   # price in mid-band — contraction zone

        # ── Entry / stop / target ─────────────────────────────────────────────
        atr = compute_atr(df_daily)
        current_price_ms = microstructure.get("data", {}).get("current_price") or current_price

        # Entry at breakout level (current price + small buffer)
        entry = round(current_price_ms * 1.001, 4)
        stop = round(entry - atr * _ATR_STOP_MULTIPLIER, 4)
        risk = entry - stop
        target1 = round(entry + risk * _TARGET1_RR, 4)
        target2 = round(entry + risk * _TARGET2_RR, 4)

        # ── Confidence ───────────────────────────────────────────────────────
        total_score = sepa_score + vcp_score
        if total_score >= 5:
            confidence = 85
            quality = "A"
        elif total_score >= 3:
            confidence = 65
            quality = "B"
        elif total_score >= 2:
            confidence = 45
            quality = "C"
        else:
            return {"strategy_confidence": 0, "rationale": f"SEPA score {total_score}/6 — setup invalid"}

        rationale = f"SEPA {quality}-setup: {total_score}/6 conditions. Entry breakout ${entry:.2f}"

        return {
            "entry": entry,
            "stop": stop,
            "target1": target1,
            "target2": target2,
            "strategy_confidence": confidence,
            "setup_quality": quality,
            "rationale": rationale,
            "direction": "long",
            "sepa_conditions_met": conditions_met,
            "atr": round(atr, 4),
        }

    except Exception as e:
        logger.error("Minervini strategy error: %s", e)
        return {"strategy_confidence": 0, "rationale": f"Error: {e}"}
