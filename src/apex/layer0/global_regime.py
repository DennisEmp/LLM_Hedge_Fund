"""
Layer 0 — Global Market Regime Detector

Classifies the overall market environment along two dimensions:

  Trend (from SPY daily bars):
    Bull        — SPY above SMA20 > SMA50, ADX(14) >= 25
    Bear        — SPY below SMA20 < SMA50, ADX(14) >= 25
    Transition  — SMA20/SMA50 recently crossed OR price vs MAs mixed
    Chop        — ADX(14) < 20 (no directional conviction)

  Volatility (from VIX):
    Low         — VIX < 15
    Medium      — 15 <= VIX < 25
    High        — 25 <= VIX < 35
    Crisis      — VIX >= 35

Usage:
  result = detect_global_regime(api_key="...")
  # result.trend, result.volatility_regime, result.vix, result.trend_strength

The result is also persisted to the apex_global_regimes DB table.
The APScheduler job calls this function every hour during market hours.

For the APEX graph, Layer 0 is a DB read — it loads the most recent
persisted result rather than re-computing on every decision cycle.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from src.tools.polygon_intraday import get_spx_bars, get_vix, get_vix_series

logger = logging.getLogger(__name__)

# ─── Classification thresholds ────────────────────────────────────────────────

_ADX_TREND_MIN = 25.0       # ADX must be >= this for Bull or Bear classification
_ADX_CHOP_MAX = 20.0        # ADX below this → Chop regardless of MA position
_VIX_LOW = 15.0
_VIX_MEDIUM = 25.0
_VIX_HIGH = 35.0
_CROSSOVER_LOOKBACK = 5     # sessions to look back for recent SMA crossover


# ─── Result type ─────────────────────────────────────────────────────────────

@dataclass
class GlobalRegimeResult:
    trend: str                      # Bull | Bear | Chop | Transition
    volatility_regime: str          # Low | Medium | High | Crisis
    vix: Optional[float]
    vix_percentile: Optional[float] # 0–1 position in 52-week range
    vix_direction: str              # rising | falling | stable
    trend_strength: float           # ADX(14)
    spx_price: Optional[float]
    sma_20: Optional[float]
    sma_50: Optional[float]
    updated_at: str                 # ISO timestamp

    @property
    def combined(self) -> str:
        """e.g. 'Bull_Medium' — used as regime key in Layer 2 strategy selector."""
        return f"{self.trend}_{self.volatility_regime}"

    def to_dict(self) -> dict:
        return asdict(self)


# ─── Technical indicators (pure pandas, no ta-lib) ───────────────────────────

def _compute_adx(df: pd.DataFrame, period: int = 14) -> float:
    """
    Compute ADX using Wilder's smoothing.
    df must have columns: high, low, close.
    Returns the latest ADX value.
    """
    if len(df) < period * 2:
        return 0.0

    high = df["high"]
    low = df["low"]
    close = df["close"]

    # True Range
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)

    # Directional Movement
    dm_plus = high.diff()
    dm_minus = -low.diff()
    dm_plus = dm_plus.where((dm_plus > 0) & (dm_plus > dm_minus), 0.0)
    dm_minus = dm_minus.where((dm_minus > 0) & (dm_minus > dm_plus), 0.0)

    # Wilder smoothing (equivalent to EWM with alpha = 1/period)
    alpha = 1.0 / period
    atr = tr.ewm(alpha=alpha, adjust=False).mean()

    di_plus = 100.0 * dm_plus.ewm(alpha=alpha, adjust=False).mean() / atr.replace(0, float("nan"))
    di_minus = 100.0 * dm_minus.ewm(alpha=alpha, adjust=False).mean() / atr.replace(0, float("nan"))

    di_sum = di_plus + di_minus
    dx = (100.0 * (di_plus - di_minus).abs() / di_sum.replace(0, float("nan"))).fillna(0.0)
    adx = dx.ewm(alpha=alpha, adjust=False).mean()

    return float(adx.iloc[-1])


def _vix_direction(vix_series: pd.Series) -> str:
    """Classify VIX direction based on 1-day change."""
    if len(vix_series) < 2:
        return "stable"
    delta = vix_series.iloc[-1] - vix_series.iloc[-2]
    if delta > 1.0:
        return "rising"
    if delta < -1.0:
        return "falling"
    return "stable"


def _vix_percentile(current_vix: float, vix_series: pd.Series) -> float:
    """Position of current VIX in its 52-week range (0 = 52w low, 1 = 52w high)."""
    if vix_series.empty:
        return 0.5
    lo = vix_series.min()
    hi = vix_series.max()
    if hi <= lo:
        return 0.5
    return float((current_vix - lo) / (hi - lo))


# ─── Trend classification ────────────────────────────────────────────────────

def _classify_trend(df: pd.DataFrame) -> tuple[str, float, float, float]:
    """
    Classify SPY daily trend.

    Returns:
        (trend_label, adx, sma_20, sma_50)
    """
    if len(df) < 52:
        return "Chop", 0.0, float(df["close"].iloc[-1]), float(df["close"].iloc[-1])

    close = df["close"]
    sma_20 = float(close.rolling(20).mean().iloc[-1])
    sma_50 = float(close.rolling(50).mean().iloc[-1])
    current = float(close.iloc[-1])
    adx = _compute_adx(df)

    if adx < _ADX_CHOP_MAX:
        return "Chop", adx, sma_20, sma_50

    # Check for recent SMA crossover (Transition)
    sma_20_series = close.rolling(20).mean()
    sma_50_series = close.rolling(50).mean()
    recent_cross = (
        (sma_20_series.iloc[-_CROSSOVER_LOOKBACK:] > sma_50_series.iloc[-_CROSSOVER_LOOKBACK:]) !=
        (sma_20_series.iloc[-_CROSSOVER_LOOKBACK-1:-1] > sma_50_series.iloc[-_CROSSOVER_LOOKBACK-1:-1])
    ).any()

    if recent_cross:
        return "Transition", adx, sma_20, sma_50

    # Confirmed trend
    if current > sma_20 and sma_20 > sma_50 and adx >= _ADX_TREND_MIN:
        return "Bull", adx, sma_20, sma_50
    if current < sma_20 and sma_20 < sma_50 and adx >= _ADX_TREND_MIN:
        return "Bear", adx, sma_20, sma_50

    return "Transition", adx, sma_20, sma_50


# ─── VIX classification ───────────────────────────────────────────────────────

def _classify_volatility(vix: float) -> str:
    if vix >= _VIX_HIGH:
        return "Crisis"
    if vix >= _VIX_MEDIUM:
        return "High"
    if vix >= _VIX_LOW:
        return "Medium"
    return "Low"


# ─── Main public function ─────────────────────────────────────────────────────

def detect_global_regime(api_key: Optional[str] = None) -> GlobalRegimeResult:
    """
    Compute the current global market regime from SPY + VIX data.

    This is the entry point called by the APScheduler hourly job.
    On any data failure, returns a safe "Chop / Medium" default so the
    APEX graph can always proceed (with conservative settings).
    """
    key = api_key or os.environ.get("POLYGON_API_KEY", "")

    # ── SPY daily data ──────────────────────────────────────────────────────
    spy_df = get_spx_bars(days_back=90, api_key=key)
    spx_price: Optional[float] = None
    trend = "Chop"
    adx = 0.0
    sma_20: Optional[float] = None
    sma_50: Optional[float] = None

    if not spy_df.empty:
        spx_price = float(spy_df["close"].iloc[-1])
        trend, adx, sma_20, sma_50 = _classify_trend(spy_df)
    else:
        logger.warning("Layer 0: could not fetch SPY data — defaulting to Chop")

    # ── VIX ────────────────────────────────────────────────────────────────
    vix_value: Optional[float] = None
    vix_pct: Optional[float] = None
    vix_dir = "stable"
    volatility_regime = "Medium"

    try:
        vix_series = get_vix_series(days_back=252, api_key=key)
        if not vix_series.empty:
            vix_value = float(vix_series.iloc[-1])
            vix_pct = _vix_percentile(vix_value, vix_series)
            vix_dir = _vix_direction(vix_series)
            volatility_regime = _classify_volatility(vix_value)
    except Exception as e:
        logger.warning("Layer 0: VIX fetch failed (%s) — defaulting to Medium", e)
        vix_value = get_vix(api_key=key)
        if vix_value is not None:
            volatility_regime = _classify_volatility(vix_value)

    result = GlobalRegimeResult(
        trend=trend,
        volatility_regime=volatility_regime,
        vix=vix_value,
        vix_percentile=vix_pct,
        vix_direction=vix_dir,
        trend_strength=adx,
        spx_price=spx_price,
        sma_20=sma_20,
        sma_50=sma_50,
        updated_at=datetime.now(timezone.utc).isoformat(),
    )

    logger.info(
        "Global regime: %s | VIX regime: %s | VIX=%.1f | ADX=%.1f | SPX=%.2f",
        result.trend,
        result.volatility_regime,
        result.vix or 0,
        result.trend_strength,
        result.spx_price or 0,
    )
    return result


# ─── DB persistence helpers ───────────────────────────────────────────────────

def persist_regime(db, result: GlobalRegimeResult) -> int:
    """
    Persist a GlobalRegimeResult to the apex_global_regimes table.
    Returns the new row id.
    """
    from app.backend.database.models import ApexGlobalRegime

    row = ApexGlobalRegime(
        trend=result.trend,
        volatility_regime=result.volatility_regime,
        vix=result.vix,
        vix_percentile=result.vix_percentile,
        vix_direction=result.vix_direction,
        trend_strength=result.trend_strength,
        spx_price=result.spx_price,
        sma_20=result.sma_20,
        sma_50=result.sma_50,
        regime_metadata=result.to_dict(),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row.id


def get_latest_regime(db) -> Optional[dict]:
    """
    Return the most recently persisted regime as a dict, or None.
    Used by the APEX graph as the Layer 0 fast-path (no API call).
    """
    from app.backend.database.models import ApexGlobalRegime

    row = db.query(ApexGlobalRegime).order_by(ApexGlobalRegime.id.desc()).first()
    if row is None:
        return None
    return {
        "trend": row.trend,
        "volatility_regime": row.volatility_regime,
        "vix": row.vix,
        "vix_percentile": row.vix_percentile,
        "vix_direction": row.vix_direction,
        "trend_strength": row.trend_strength,
        "spx_price": row.spx_price,
        "sma_20": row.sma_20,
        "sma_50": row.sma_50,
        "updated_at": row.created_at.isoformat() if row.created_at else None,
        "db_id": row.id,
    }


# ─── LangGraph node ───────────────────────────────────────────────────────────

def run_regime_node(state: dict) -> dict:
    """
    Layer 0 LangGraph node.

    Fast-path: reads the latest cached regime from DB (updated hourly by APScheduler).
    If no cached regime exists (first run / DB empty), computes live.
    """
    import os
    db = state.get("_db")
    api_keys = state.get("api_keys") or {}
    api_key = api_keys.get("POLYGON_API_KEY") or os.environ.get("POLYGON_API_KEY", "")

    if db is not None:
        cached = get_latest_regime(db)
        if cached:
            logger.info("L0 regime: using cached %s/%s VIX=%.1f",
                        cached.get("trend"), cached.get("volatility_regime"), cached.get("vix") or 0)
            return {"global_regime": cached}

    logger.info("L0 regime: no cache — computing live")
    result = detect_global_regime(api_key=api_key)
    regime_dict = result.to_dict()
    if db is not None:
        try:
            persist_regime(db, result)
        except Exception as e:
            logger.warning("L0 regime persist failed: %s", e)
    return {"global_regime": regime_dict}
