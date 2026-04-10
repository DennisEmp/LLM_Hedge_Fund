"""Multi-Timeframe Analyzer — Gap 7A.

Philosophy: *timeframe superiore filtra, timeframe inferiore entra*
  - Daily (D): identifies primary trend and macro levels
  - 4-Hour (4H): intermediate filter
  - 15-Minute (15M): APEX entry timeframe (already handled by existing agents)

Hard filter rules for strategy_selector.py:
  A LONG trade is valid only when:
    daily_bias == "bullish" AND h4_trend == "uptrend" AND APEX swarm == bullish
  A SHORT trade is valid only when:
    daily_bias == "bearish" AND h4_trend == "downtrend" AND APEX swarm == bearish
  Otherwise: mtf_aligned = False → strategy confidence penalty applied in L2

APScheduler: computed every 15 minutes (aligned with APEX cadence).
ApexState fields: mtf_analysis (dict with daily_bias, h4_trend, weekly_momentum, mtf_aligned)
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests

logger = logging.getLogger(__name__)

_POLY_BASE = "https://api.polygon.io"
_TIMEOUT = 12


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class MTFSnapshot:
    ticker: str
    timestamp: datetime
    # Daily timeframe
    daily_bias: str          # "bullish" | "bearish" | "neutral"
    daily_close: float
    ema_20_daily: float
    ema_50_daily: float
    ema_200_daily: float
    weekly_high: float
    weekly_low: float
    weekly_momentum: float   # slope of EMA20 over last 5 daily bars (pct change)
    adx_14_daily: float      # trend strength
    # 4H timeframe
    h4_trend: str            # "uptrend" | "downtrend" | "ranging"
    h4_close: float
    h4_vwap: float
    h4_rsi: float
    h4_hh_hl: bool           # Higher High + Higher Low pattern
    h4_lh_ll: bool           # Lower High + Lower Low pattern
    # Composite
    mtf_aligned: bool        # True when all timeframes agree
    alignment_direction: str  # "bullish" | "bearish" | "none"


# ---------------------------------------------------------------------------
# Polygon helpers
# ---------------------------------------------------------------------------

def _get_daily_bars(ticker: str, api_key: str, n: int = 60) -> list[dict]:
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=n + 30)).strftime("%Y-%m-%d")
    try:
        url = f"{_POLY_BASE}/v2/aggs/ticker/{ticker.upper()}/range/1/day/{start}/{end}"
        resp = requests.get(url, params={"adjusted": "true", "sort": "asc",
                                          "limit": n, "apiKey": api_key}, timeout=_TIMEOUT)
        if resp.status_code == 200:
            return resp.json().get("results", [])[-n:]
        return []
    except Exception as exc:
        logger.debug("Daily bars fetch error %s: %s", ticker, exc)
        return []


def _get_h4_bars(ticker: str, api_key: str, n: int = 30) -> list[dict]:
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=10)).strftime("%Y-%m-%d")
    try:
        url = f"{_POLY_BASE}/v2/aggs/ticker/{ticker.upper()}/range/4/hour/{start}/{end}"
        resp = requests.get(url, params={"adjusted": "true", "sort": "asc",
                                          "limit": n, "apiKey": api_key}, timeout=_TIMEOUT)
        if resp.status_code == 200:
            return resp.json().get("results", [])
        return []
    except Exception as exc:
        logger.debug("4H bars fetch error %s: %s", ticker, exc)
        return []


# ---------------------------------------------------------------------------
# Indicator helpers (pure — no pandas dependency)
# ---------------------------------------------------------------------------

def _ema(values: list[float], period: int) -> list[float]:
    """Compute EMA using the standard multiplier method."""
    if len(values) < period:
        return [values[-1]] * len(values) if values else []
    k = 2.0 / (period + 1)
    ema = [sum(values[:period]) / period]
    for v in values[period:]:
        ema.append(v * k + ema[-1] * (1 - k))
    # Pad start with first value
    pad = [ema[0]] * (period - 1)
    return pad + ema


def _rsi(closes: list[float], period: int = 14) -> float:
    """Compute RSI from close prices. Returns 50.0 on insufficient data."""
    if len(closes) < period + 1:
        return 50.0
    gains, losses = [], []
    for i in range(1, len(closes)):
        diff = closes[i] - closes[i - 1]
        gains.append(max(0.0, diff))
        losses.append(max(0.0, -diff))
    avg_gain = sum(gains[-period:]) / period
    avg_loss = sum(losses[-period:]) / period
    if avg_loss < 1e-10:
        return 100.0
    rs = avg_gain / avg_loss
    return round(100.0 - 100.0 / (1.0 + rs), 2)


def _adx(bars: list[dict], period: int = 14) -> float:
    """Simplified ADX computation. Returns 0.0 on insufficient data."""
    if len(bars) < period + 1:
        return 0.0
    tr_list, pdm_list, ndm_list = [], [], []
    for i in range(1, len(bars)):
        h, lo, c_prev = bars[i]["h"], bars[i]["l"], bars[i - 1]["c"]
        tr = max(h - lo, abs(h - c_prev), abs(lo - c_prev))
        pdm = max(0.0, h - bars[i - 1]["h"])
        ndm = max(0.0, bars[i - 1]["l"] - lo)
        if pdm > ndm:
            ndm = 0.0
        else:
            pdm = 0.0
        tr_list.append(tr); pdm_list.append(pdm); ndm_list.append(ndm)

    atr = sum(tr_list[-period:]) / period
    if atr < 1e-10:
        return 0.0
    pdi = sum(pdm_list[-period:]) / atr * 100
    ndi = sum(ndm_list[-period:]) / atr * 100
    dx = abs(pdi - ndi) / (pdi + ndi) * 100 if (pdi + ndi) > 0 else 0.0
    return round(dx, 1)


def _vwap_from_bars(bars: list[dict]) -> float:
    """Compute VWAP from a list of OHLCV dicts."""
    cum_pv = sum((b["h"] + b["l"] + b["c"]) / 3 * b.get("v", 1) for b in bars)
    cum_v = sum(b.get("v", 1) for b in bars)
    return round(cum_pv / cum_v, 4) if cum_v > 0 else 0.0


# ---------------------------------------------------------------------------
# Analysis logic
# ---------------------------------------------------------------------------

def _analyze_daily(bars: list[dict]) -> dict:
    if not bars or len(bars) < 20:
        return {"daily_bias": "neutral", "daily_close": 0.0,
                "ema_20": 0.0, "ema_50": 0.0, "ema_200": 0.0,
                "weekly_high": 0.0, "weekly_low": 0.0,
                "weekly_momentum": 0.0, "adx_14": 0.0}

    closes = [float(b["c"]) for b in bars]
    ema20_series = _ema(closes, 20)
    ema50_series = _ema(closes, 50) if len(closes) >= 50 else ema20_series
    ema200_series = _ema(closes, 200) if len(closes) >= 200 else ema50_series

    ema20 = ema20_series[-1]
    ema50 = ema50_series[-1]
    ema200 = ema200_series[-1]
    close = closes[-1]

    # Weekly high/low (last 5 trading days)
    last5 = bars[-5:] if len(bars) >= 5 else bars
    weekly_high = max(b["h"] for b in last5)
    weekly_low = min(b["l"] for b in last5)

    # Weekly momentum: pct change of EMA20 over last 5 bars
    if len(ema20_series) >= 5:
        ema20_5ago = ema20_series[-5]
        weekly_momentum = (ema20 - ema20_5ago) / ema20_5ago * 100 if ema20_5ago > 0 else 0.0
    else:
        weekly_momentum = 0.0

    adx = _adx(bars)

    # Daily bias
    if close > ema20 > ema50 and weekly_momentum > 0:
        daily_bias = "bullish"
    elif close < ema20 < ema50 and weekly_momentum < 0:
        daily_bias = "bearish"
    else:
        daily_bias = "neutral"

    return {
        "daily_bias": daily_bias,
        "daily_close": round(close, 4),
        "ema_20": round(ema20, 4),
        "ema_50": round(ema50, 4),
        "ema_200": round(ema200, 4),
        "weekly_high": round(weekly_high, 4),
        "weekly_low": round(weekly_low, 4),
        "weekly_momentum": round(weekly_momentum, 3),
        "adx_14": adx,
    }


def _analyze_h4(bars: list[dict]) -> dict:
    if not bars or len(bars) < 5:
        return {"h4_trend": "ranging", "h4_close": 0.0, "h4_vwap": 0.0,
                "h4_rsi": 50.0, "hh_hl": False, "lh_ll": False}

    closes = [float(b["c"]) for b in bars]
    highs  = [float(b["h"]) for b in bars]
    lows   = [float(b["l"]) for b in bars]

    h4_rsi = _rsi(closes)
    h4_vwap = _vwap_from_bars(bars[-10:])

    # Swing structure: compare last 3 highs and lows
    hh_hl = (highs[-1] > highs[-2] > highs[-3] and lows[-1] > lows[-2] > lows[-3])
    lh_ll = (highs[-1] < highs[-2] < highs[-3] and lows[-1] < lows[-2] < lows[-3])

    # RSI-based trend confirmation
    if hh_hl and h4_rsi > 50:
        h4_trend = "uptrend"
    elif lh_ll and h4_rsi < 50:
        h4_trend = "downtrend"
    else:
        h4_trend = "ranging"

    return {
        "h4_trend": h4_trend,
        "h4_close": round(closes[-1], 4),
        "h4_vwap": h4_vwap,
        "h4_rsi": h4_rsi,
        "hh_hl": hh_hl,
        "lh_ll": lh_ll,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_mtf_analysis(ticker: str, api_key: str = "") -> MTFSnapshot:
    """Compute multi-timeframe analysis for a ticker."""
    api_key = api_key or os.environ.get("POLYGON_API_KEY", "")

    daily_bars = _get_daily_bars(ticker, api_key)
    h4_bars = _get_h4_bars(ticker, api_key)

    d = _analyze_daily(daily_bars)
    h = _analyze_h4(h4_bars)

    # MTF alignment check
    daily_bias = d["daily_bias"]
    h4_trend = h["h4_trend"]
    mtf_aligned = False
    alignment_dir = "none"

    if daily_bias == "bullish" and h4_trend == "uptrend":
        mtf_aligned = True
        alignment_dir = "bullish"
    elif daily_bias == "bearish" and h4_trend == "downtrend":
        mtf_aligned = True
        alignment_dir = "bearish"

    return MTFSnapshot(
        ticker=ticker.upper(),
        timestamp=datetime.now(timezone.utc),
        daily_bias=daily_bias,
        daily_close=d["daily_close"],
        ema_20_daily=d["ema_20"],
        ema_50_daily=d["ema_50"],
        ema_200_daily=d["ema_200"],
        weekly_high=d["weekly_high"],
        weekly_low=d["weekly_low"],
        weekly_momentum=d["weekly_momentum"],
        adx_14_daily=d["adx_14"],
        h4_trend=h4_trend,
        h4_close=h["h4_close"],
        h4_vwap=h["h4_vwap"],
        h4_rsi=h["h4_rsi"],
        h4_hh_hl=h["hh_hl"],
        h4_lh_ll=h["lh_ll"],
        mtf_aligned=mtf_aligned,
        alignment_direction=alignment_dir,
    )


def mtf_to_state_dict(snap: MTFSnapshot) -> dict:
    """Convert MTFSnapshot to ApexState-compatible dict."""
    return {
        "daily_bias": snap.daily_bias,
        "h4_trend": snap.h4_trend,
        "weekly_momentum": snap.weekly_momentum,
        "mtf_aligned": snap.mtf_aligned,
        "alignment_direction": snap.alignment_direction,
        "ema_20_daily": snap.ema_20_daily,
        "ema_50_daily": snap.ema_50_daily,
        "weekly_high": snap.weekly_high,
        "weekly_low": snap.weekly_low,
        "adx_14_daily": snap.adx_14_daily,
        "h4_rsi": snap.h4_rsi,
        "h4_vwap": snap.h4_vwap,
    }
