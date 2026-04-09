"""
Layer 1 — Macro Intelligence Agent

Assesses the broad macro environment for the target ticker.

Inputs (from Polygon.io, no LLM needed — pure computation):
  - VIX level and structure (spot vs 20-day MA → contango/backwardation proxy)
  - SPY vs QQQ relative strength (growth vs defensive rotation)
  - 7 sector ETF returns over last 5 days (XLK, XLV, XLF, XLE, XLI, XLU, XLP)
  - Sector rotation signal: are we rotating into offensive or defensive sectors?
  - Put/call ratio proxy (if options data available from Polygon)

Output report:
  {
    "signal":             "bullish" | "bearish" | "neutral"
    "confidence":         int 0-100
    "key_observations":   list[str]  (max 4 structured strings)
    "data": {
      "vix":              float
      "vix_vs_ma20":      float  (VIX - 20-day MA, negative = complacency)
      "spy_5d_return":    float  (%)
      "qqq_5d_return":    float  (%)
      "sector_rotation":  "offensive" | "defensive" | "neutral"
      "top_sector":       str   (ETF ticker of best 5d performer)
      "worst_sector":     str
    }
  }
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

from src.tools.polygon_intraday import get_agg_bars, get_vix_series

logger = logging.getLogger(__name__)

_OFFENSIVE_SECTORS = {"XLK", "XLY", "XLC"}          # tech, discretionary, comms
_DEFENSIVE_SECTORS = {"XLU", "XLP", "XLV", "XLRE"}  # utilities, staples, health, real estate
_ALL_SECTORS = ["XLK", "XLV", "XLF", "XLE", "XLI", "XLU", "XLP", "XLY", "XLC"]


def _fetch_5d_return(ticker: str, api_key: str) -> Optional[float]:
    """5-day price return in %."""
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=15)).strftime("%Y-%m-%d")
    df = get_agg_bars(ticker, 1, "day", start, end, api_key=api_key)
    if df is None or len(df) < 2:
        return None
    ret = (float(df["close"].iloc[-1]) / float(df["close"].iloc[-6]) - 1) * 100
    return round(ret, 4)


def _sector_rotation(sector_returns: dict[str, float]) -> str:
    """Classify sector rotation as offensive, defensive, or neutral."""
    off_returns = [v for k, v in sector_returns.items() if k in _OFFENSIVE_SECTORS]
    def_returns = [v for k, v in sector_returns.items() if k in _DEFENSIVE_SECTORS]
    if not off_returns or not def_returns:
        return "neutral"
    avg_off = sum(off_returns) / len(off_returns)
    avg_def = sum(def_returns) / len(def_returns)
    if avg_off > avg_def + 0.5:
        return "offensive"
    if avg_def > avg_off + 0.5:
        return "defensive"
    return "neutral"


async def run(state: dict) -> dict:
    """
    Macro Intelligence Agent — async, called by swarm orchestrator.
    Reads: state["api_keys"], state["global_regime"]
    Writes: state["swarm_reports"]["macro"]
    """
    api_key = (state.get("api_keys") or {}).get("POLYGON_API_KEY") or os.environ.get("POLYGON_API_KEY", "")
    regime = state.get("global_regime", {})

    report = _run_macro(api_key, regime)
    return {"swarm_reports": {"macro": report}}


def _run_macro(api_key: str, regime: dict) -> dict:
    try:
        end = datetime.now().strftime("%Y-%m-%d")
        start = (datetime.now() - timedelta(days=40)).strftime("%Y-%m-%d")

        # ── VIX structure ────────────────────────────────────────────────────
        vix_series = get_vix_series(days_back=40, api_key=api_key)
        current_vix = regime.get("vix") or (float(vix_series.iloc[-1]) if not vix_series.empty else None)
        vix_ma20 = float(vix_series.rolling(20).mean().iloc[-1]) if len(vix_series) >= 20 else current_vix
        vix_vs_ma = round((current_vix or 0) - (vix_ma20 or 0), 2)

        # ── SPY / QQQ 5-day returns ───────────────────────────────────────────
        spy_ret = _fetch_5d_return("SPY", api_key) or 0.0
        qqq_ret = _fetch_5d_return("QQQ", api_key) or 0.0

        # ── Sector ETF returns ────────────────────────────────────────────────
        sector_returns: dict[str, float] = {}
        for etf in _ALL_SECTORS:
            ret = _fetch_5d_return(etf, api_key)
            if ret is not None:
                sector_returns[etf] = ret

        rotation = _sector_rotation(sector_returns)
        sorted_sectors = sorted(sector_returns.items(), key=lambda x: x[1], reverse=True)
        top_sector = sorted_sectors[0][0] if sorted_sectors else "N/A"
        worst_sector = sorted_sectors[-1][0] if sorted_sectors else "N/A"

        # ── Signal logic ─────────────────────────────────────────────────────
        bull_score = 0
        bear_score = 0
        observations = []

        # VIX direction
        vix_dir = regime.get("vix_direction", "stable")
        if current_vix and current_vix < 20 and vix_vs_ma < 0:
            bull_score += 2
            observations.append(f"VIX={current_vix:.1f} below 20-day MA — low fear environment")
        elif current_vix and current_vix > 25:
            bear_score += 2
            observations.append(f"VIX={current_vix:.1f} elevated — risk-off pressure")
        if vix_dir == "falling":
            bull_score += 1
            observations.append("VIX declining — improving sentiment")
        elif vix_dir == "rising":
            bear_score += 1
            observations.append("VIX rising — increasing fear")

        # Sector rotation
        if rotation == "offensive":
            bull_score += 2
            observations.append(f"Offensive sector rotation — {top_sector} leading")
        elif rotation == "defensive":
            bear_score += 2
            observations.append(f"Defensive sector rotation — {top_sector} leading")

        # QQQ vs SPY (growth vs value)
        if qqq_ret > spy_ret + 0.5:
            bull_score += 1
            observations.append(f"QQQ outperforming SPY ({qqq_ret:+.1f}% vs {spy_ret:+.1f}%)")
        elif spy_ret > qqq_ret + 0.5:
            bear_score += 1
            observations.append(f"SPY outperforming QQQ — rotation to value/defensive")

        # Determine signal
        net = bull_score - bear_score
        if net >= 2:
            signal, confidence = "bullish", min(50 + net * 10, 85)
        elif net <= -2:
            signal, confidence = "bearish", min(50 + abs(net) * 10, 85)
        else:
            signal, confidence = "neutral", 40

        return {
            "signal": signal,
            "confidence": confidence,
            "key_observations": observations[:4],
            "data": {
                "vix": current_vix,
                "vix_vs_ma20": vix_vs_ma,
                "spy_5d_return": spy_ret,
                "qqq_5d_return": qqq_ret,
                "sector_rotation": rotation,
                "top_sector": top_sector,
                "worst_sector": worst_sector,
                "sector_returns": sector_returns,
            },
        }

    except Exception as e:
        logger.error("Macro agent error: %s", e)
        return {
            "signal": "neutral",
            "confidence": 0,
            "key_observations": [f"Error: {e}"],
            "data": {},
        }
