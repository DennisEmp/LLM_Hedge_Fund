"""
Technical indicators — pure pandas, no ta-lib dependency.

All functions accept a DataFrame with columns: open, high, low, close, volume.
All functions return scalar values or small dicts of scalars (JSON-serialisable).

Public API:
  compute_rsi(close, period=14) → float
  compute_macd(close) → {"macd": float, "signal": float, "histogram": float}
  compute_bollinger(close, period=20, std_mult=2.0)
      → {"upper": float, "middle": float, "lower": float, "pct_b": float}
  compute_atr(df, period=14) → float
  compute_ema(close, period) → pd.Series
  compute_vwap(df) → float   (session VWAP from first bar to last bar in df)
  compute_volume_profile(df, bins=20)
      → {"poc": float, "value_area_high": float, "value_area_low": float, "levels": list}
  compute_roc(close, period=10) → float   (rate of change %)
  classify_trend(close, fast=20, slow=50) → "uptrend" | "downtrend" | "sideways"
  get_support_resistance(df, window=20)
      → {"support": float, "resistance": float}
"""
from __future__ import annotations

import pandas as pd
import numpy as np


# ─── EMA ─────────────────────────────────────────────────────────────────────

def compute_ema(close: pd.Series, period: int) -> pd.Series:
    return close.ewm(span=period, adjust=False).mean()


# ─── RSI ─────────────────────────────────────────────────────────────────────

def compute_rsi(close: pd.Series, period: int = 14) -> float:
    """Compute RSI. Returns 50.0 if insufficient data."""
    if len(close) < period + 1:
        return 50.0
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    return float(val) if not np.isnan(val) else 50.0


# ─── MACD ────────────────────────────────────────────────────────────────────

def compute_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> dict:
    """Returns {"macd": float, "signal": float, "histogram": float}."""
    ema_fast = compute_ema(close, fast)
    ema_slow = compute_ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return {
        "macd": round(float(macd_line.iloc[-1]), 4),
        "signal": round(float(signal_line.iloc[-1]), 4),
        "histogram": round(float(histogram.iloc[-1]), 4),
    }


# ─── Bollinger Bands ──────────────────────────────────────────────────────────

def compute_bollinger(
    close: pd.Series,
    period: int = 20,
    std_mult: float = 2.0,
) -> dict:
    """
    Returns {"upper": float, "middle": float, "lower": float, "pct_b": float}
    pct_b = (close - lower) / (upper - lower), 0 = at lower band, 1 = at upper.
    """
    middle = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = middle + std_mult * std
    lower = middle - std_mult * std
    last_close = float(close.iloc[-1])
    u = float(upper.iloc[-1])
    m = float(middle.iloc[-1])
    lo = float(lower.iloc[-1])
    pct_b = (last_close - lo) / (u - lo) if (u - lo) > 1e-9 else 0.5
    return {
        "upper": round(u, 4),
        "middle": round(m, 4),
        "lower": round(lo, 4),
        "pct_b": round(pct_b, 4),
    }


# ─── ATR ─────────────────────────────────────────────────────────────────────

def compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    """Average True Range — uses columns high, low, close."""
    high = df["high"]
    low = df["low"]
    close = df["close"]
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    val = float(atr.iloc[-1])
    return round(val, 4) if not np.isnan(val) else 0.0


# ─── ROC ─────────────────────────────────────────────────────────────────────

def compute_roc(close: pd.Series, period: int = 10) -> float:
    """Rate of Change in %."""
    if len(close) <= period:
        return 0.0
    prev = float(close.iloc[-(period + 1)])
    curr = float(close.iloc[-1])
    if prev == 0:
        return 0.0
    return round((curr - prev) / prev * 100, 4)


# ─── VWAP (session) ───────────────────────────────────────────────────────────

def compute_vwap(df: pd.DataFrame) -> float:
    """
    Session VWAP from all bars in df.
    df must have columns: high, low, close, volume.
    Uses typical price = (high + low + close) / 3.
    """
    if df.empty:
        return 0.0
    typical = (df["high"] + df["low"] + df["close"]) / 3
    cum_vol = df["volume"].cumsum()
    cum_tp_vol = (typical * df["volume"]).cumsum()
    vwap_series = cum_tp_vol / cum_vol.replace(0, float("nan"))
    val = float(vwap_series.iloc[-1])
    return round(val, 4) if not np.isnan(val) else float(df["close"].iloc[-1])


# ─── Volume Profile ───────────────────────────────────────────────────────────

def compute_volume_profile(df: pd.DataFrame, bins: int = 20) -> dict:
    """
    Compute a volume profile (distribution of volume across price levels).

    Returns:
      poc:             float — Point of Control (price level with most volume)
      value_area_high: float — upper bound of 70% value area
      value_area_low:  float — lower bound of 70% value area
      levels:          list[{price_mid: float, volume: float}]
    """
    if df.empty or len(df) < 3:
        return {"poc": 0.0, "value_area_high": 0.0, "value_area_low": 0.0, "levels": []}

    typical = (df["high"] + df["low"] + df["close"]) / 3
    lo = float(typical.min())
    hi = float(typical.max())
    if hi <= lo:
        return {"poc": lo, "value_area_high": hi, "value_area_low": lo, "levels": []}

    bin_edges = np.linspace(lo, hi, bins + 1)
    bin_mids = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Distribute volume proportionally across the bar's price range
    vol_per_bin = np.zeros(bins)
    for _, row in df.iterrows():
        bar_lo = min(row["low"], row["high"])
        bar_hi = max(row["low"], row["high"])
        vol = row["volume"]
        # Find bins that overlap with this bar
        in_range = (bin_edges[1:] >= bar_lo) & (bin_edges[:-1] <= bar_hi)
        n_overlap = in_range.sum()
        if n_overlap > 0:
            vol_per_bin[in_range] += vol / n_overlap

    poc_idx = int(np.argmax(vol_per_bin))
    poc = float(bin_mids[poc_idx])

    # Value Area: accumulate 70% of total volume starting from POC
    total_vol = vol_per_bin.sum()
    target = total_vol * 0.70
    va_idx = [poc_idx]
    accum = vol_per_bin[poc_idx]
    lo_ptr, hi_ptr = poc_idx - 1, poc_idx + 1

    while accum < target and (lo_ptr >= 0 or hi_ptr < bins):
        lo_add = vol_per_bin[lo_ptr] if lo_ptr >= 0 else 0
        hi_add = vol_per_bin[hi_ptr] if hi_ptr < bins else 0
        if lo_add >= hi_add and lo_ptr >= 0:
            accum += lo_add
            va_idx.append(lo_ptr)
            lo_ptr -= 1
        elif hi_ptr < bins:
            accum += hi_add
            va_idx.append(hi_ptr)
            hi_ptr += 1
        else:
            break

    va_high = float(bin_mids[max(va_idx)])
    va_low = float(bin_mids[min(va_idx)])

    levels = [
        {"price_mid": round(float(bin_mids[i]), 4), "volume": round(float(vol_per_bin[i]), 0)}
        for i in range(bins)
    ]

    return {
        "poc": round(poc, 4),
        "value_area_high": round(va_high, 4),
        "value_area_low": round(va_low, 4),
        "levels": levels,
    }


# ─── Trend ───────────────────────────────────────────────────────────────────

def classify_trend(close: pd.Series, fast: int = 20, slow: int = 50) -> str:
    """'uptrend' | 'downtrend' | 'sideways'"""
    if len(close) < slow:
        return "sideways"
    ema_fast = float(compute_ema(close, fast).iloc[-1])
    ema_slow = float(compute_ema(close, slow).iloc[-1])
    current = float(close.iloc[-1])
    if current > ema_fast > ema_slow:
        return "uptrend"
    if current < ema_fast < ema_slow:
        return "downtrend"
    return "sideways"


# ─── Support / Resistance ─────────────────────────────────────────────────────

def get_support_resistance(df: pd.DataFrame, window: int = 20) -> dict:
    """
    Simple pivot-based support/resistance using rolling min/max.
    Returns {"support": float, "resistance": float}
    """
    if len(df) < window:
        return {"support": float(df["low"].min()), "resistance": float(df["high"].max())}
    support = float(df["low"].rolling(window).min().iloc[-1])
    resistance = float(df["high"].rolling(window).max().iloc[-1])
    return {"support": round(support, 4), "resistance": round(resistance, 4)}
