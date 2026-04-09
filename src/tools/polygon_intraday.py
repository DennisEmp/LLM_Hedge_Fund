"""
Polygon.io intraday OHLCV and market data fetching for APEX.

All functions gracefully return empty DataFrame / None on failure so callers
can decide whether to abort or fall back.

Environment variable: POLYGON_API_KEY

Public API:
  get_agg_bars(ticker, multiplier, timespan, from_date, to_date, api_key)
      → pd.DataFrame  columns: open, high, low, close, volume, vwap, timestamp

  get_vix(api_key) → float | None
      Current VIX index value. Falls back to SPY realised-vol proxy if I:VIX
      is not accessible on the account plan.

  get_spx_bars(days_back, api_key) → pd.DataFrame
      Daily SPY bars for the last N calendar days.

  get_current_price(ticker, api_key) → float | None
  is_market_open(api_key) → bool
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

_BASE = "https://api.polygon.io"
_TIMEOUT = 10  # seconds


def _key(api_key: Optional[str] = None) -> str:
    k = api_key or os.environ.get("POLYGON_API_KEY", "")
    if not k:
        raise ValueError("POLYGON_API_KEY is not set")
    return k


def _get(path: str, params: dict, api_key: str) -> dict:
    """Raw GET helper with auth and basic error handling."""
    params["apiKey"] = api_key
    try:
        resp = requests.get(f"{_BASE}{path}", params=params, timeout=_TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except requests.HTTPError as e:
        logger.warning("Polygon HTTP error %s for %s: %s", resp.status_code, path, e)
        return {}
    except Exception as e:
        logger.warning("Polygon request failed for %s: %s", path, e)
        return {}


# ─── Core aggregates fetch ────────────────────────────────────────────────────

def get_agg_bars(
    ticker: str,
    multiplier: int,
    timespan: str,
    from_date: str,
    to_date: str,
    api_key: Optional[str] = None,
    adjusted: bool = True,
) -> pd.DataFrame:
    """
    Fetch OHLCV aggregate bars from Polygon.io.

    Args:
        ticker:     Polygon ticker symbol (e.g. "SPY", "AAPL", "I:VIX")
        multiplier: Size of the timespan multiplier (e.g. 5 for 5-minute bars)
        timespan:   "minute" | "hour" | "day" | "week"
        from_date:  "YYYY-MM-DD"
        to_date:    "YYYY-MM-DD"

    Returns:
        DataFrame with columns: open, high, low, close, volume, vwap, timestamp (UTC)
        Empty DataFrame on failure.
    """
    key = _key(api_key)
    path = f"/v2/aggs/ticker/{ticker}/range/{multiplier}/{timespan}/{from_date}/{to_date}"
    params = {
        "adjusted": "true" if adjusted else "false",
        "sort": "asc",
        "limit": 50000,
    }
    data = _get(path, params, key)
    results = data.get("results") or []
    if not results:
        logger.debug("No bars returned for %s %sm from %s to %s", ticker, multiplier, from_date, to_date)
        return pd.DataFrame()

    df = pd.DataFrame(results).rename(columns={
        "o": "open", "h": "high", "l": "low", "c": "close",
        "v": "volume", "vw": "vwap", "t": "timestamp",
    })
    # Convert ms epoch to UTC datetime index
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df[["timestamp", "open", "high", "low", "close", "volume", "vwap"]].copy()
    df.set_index("timestamp", inplace=True)
    return df


# ─── VIX ─────────────────────────────────────────────────────────────────────

def get_vix(api_key: Optional[str] = None, days_back: int = 252) -> Optional[float]:
    """
    Return the latest VIX value.

    Tries I:VIX (CBOE index) first. If that fails (plan restriction), falls back
    to a 20-day annualised realised volatility proxy from SPY.
    """
    key = _key(api_key)
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    vix_df = get_agg_bars("I:VIX", 1, "day", start, end, api_key=key)
    if not vix_df.empty:
        return float(vix_df["close"].iloc[-1])

    logger.info("I:VIX not available — using SPY realised-vol proxy for VIX")
    spy_df = get_spx_bars(days_back=30, api_key=key)
    if spy_df.empty:
        return None
    returns = spy_df["close"].pct_change().dropna()
    if len(returns) < 5:
        return None
    realised_vol_ann = float(returns.std() * (252 ** 0.5) * 100)
    return realised_vol_ann


def get_vix_series(days_back: int = 252, api_key: Optional[str] = None) -> pd.Series:
    """
    Return a daily VIX time series for the past N calendar days.
    Used to compute VIX 52-week percentile.
    """
    key = _key(api_key)
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    df = get_agg_bars("I:VIX", 1, "day", start, end, api_key=key)
    if not df.empty:
        return df["close"]

    # Proxy: SPY realised vol rolling 20-day
    spy = get_spx_bars(days_back=days_back + 30, api_key=key)
    if spy.empty:
        return pd.Series(dtype=float)
    ret = spy["close"].pct_change()
    return ret.rolling(20).std() * (252 ** 0.5) * 100


# ─── SPY / SPX ───────────────────────────────────────────────────────────────

def get_spx_bars(days_back: int = 60, api_key: Optional[str] = None) -> pd.DataFrame:
    """
    Daily OHLCV bars for SPY for the last N calendar days.
    Used by the global regime detector.
    """
    key = _key(api_key)
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=days_back + 30)).strftime("%Y-%m-%d")
    return get_agg_bars("SPY", 1, "day", start, end, api_key=key)


# ─── Current price ────────────────────────────────────────────────────────────

def get_current_price(ticker: str, api_key: Optional[str] = None) -> Optional[float]:
    """Latest trade price from Polygon snapshot endpoint."""
    key = _key(api_key)
    data = _get(f"/v2/snapshot/locale/us/markets/stocks/tickers/{ticker}", {}, key)
    try:
        return float(data["ticker"]["day"]["c"])
    except (KeyError, TypeError, ValueError):
        pass
    # Fallback: last bar from today
    today = datetime.now().strftime("%Y-%m-%d")
    yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    df = get_agg_bars(ticker, 1, "day", yesterday, today, api_key=key)
    if not df.empty:
        return float(df["close"].iloc[-1])
    return None


# ─── Market status ────────────────────────────────────────────────────────────

def is_market_open(api_key: Optional[str] = None) -> bool:
    """
    True if the US equities market is currently open.
    Falls back to a time-based heuristic if the API call fails.
    """
    try:
        key = _key(api_key)
        data = _get("/v1/marketstatus/now", {}, key)
        return data.get("market") == "open"
    except Exception:
        pass

    # Heuristic fallback: Mon–Fri 09:30–16:00 ET
    from zoneinfo import ZoneInfo
    now_et = datetime.now(ZoneInfo("America/New_York"))
    if now_et.weekday() >= 5:  # weekend
        return False
    open_time = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
    close_time = now_et.replace(hour=16, minute=0, second=0, microsecond=0)
    return open_time <= now_et < close_time
