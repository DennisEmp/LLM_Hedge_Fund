"""Market-Implied Calibration — Gap 6A.

MarketImpliedCalibrator computes the market-implied probability of a price move
using ATM implied volatility (Black-Scholes), then measures how far the APEX
swarm consensus is from that market estimate via KL divergence.

Integration point: called at the END of trader_agent.py AFTER Kelly sizing,
as a final adjustment factor on kelly_size.

KL divergence logic:
  KL(swarm || market) = p_swarm * log(p_swarm/p_market) + (1-p_swarm) * log((1-p_swarm)/(1-p_market))
  KL > 0.3  → swarm too far from market → apply "gravity pull" (30% blend toward market)
  KL < 0.05 → swarm aligns with market   → 10% confidence boost
  0.05-0.30 → no adjustment

DB: saves KL divergence record to CalibrationRecord (extended from Gap 3).
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import requests

logger = logging.getLogger(__name__)

_POLY_BASE = "https://api.polygon.io"
_TIMEOUT = 10
_KL_HIGH_THRESHOLD = 0.30    # too far from market → gravity pull
_KL_LOW_THRESHOLD  = 0.05    # well-aligned → confidence boost
_GRAVITY_PULL_WEIGHT = 0.30  # blend 30% toward market-implied
_CONFIDENCE_BOOST   = 0.10   # 10% boost when aligned
_MIN_PROB = 1e-6             # floor to avoid log(0)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class CalibrationAdjustment:
    ticker: str
    swarm_prob: float           # P(move > X%) inferred from swarm confidence
    market_implied_prob: float  # P(move > X%) from ATM IV
    kl_divergence: float        # KL(swarm || market)
    regime: str                 # "aligned" | "divergent" | "neutral"
    kelly_adjustment: float     # multiplier to apply to kelly_size (e.g. 0.85 or 1.10)
    reasoning: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Black-Scholes helpers
# ---------------------------------------------------------------------------

def _norm_cdf(x: float) -> float:
    """Approximation of the standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _market_implied_move_prob(iv_atm: float, days_to_expiry: int = 7) -> float:
    """
    Compute market-implied probability that the stock moves > 1 std dev in either direction
    over the specified horizon, using ATM IV as volatility estimate.

    Formula:
        sigma = iv_atm * sqrt(T)   where T = days/252
        p_move = 2 * N(-1) ≈ 2 * (1 - N(1)) ≈ 0.317 for 1 std dev

    Calibrated: we return P(|return| > 0.5*sigma) as "significant move" threshold.
    """
    T = days_to_expiry / 252.0
    sigma = iv_atm * math.sqrt(T)
    if sigma <= 0:
        return 0.5
    # P(price moves more than half a sigma in either direction)
    threshold = 0.5 * sigma
    d = threshold / sigma   # = 0.5
    p_move = 2.0 * (1.0 - _norm_cdf(d))
    return round(max(_MIN_PROB, min(1.0 - _MIN_PROB, p_move)), 6)


# ---------------------------------------------------------------------------
# Polygon ATM IV fetch
# ---------------------------------------------------------------------------

def _fetch_atm_iv(ticker: str, api_key: str) -> float:
    """Fetch 1-week ATM implied volatility from Polygon options snapshot."""
    try:
        url = f"{_POLY_BASE}/v3/snapshot/options/{ticker.upper()}"
        resp = requests.get(url, params={
            "apiKey": api_key,
            "limit": 50,
        }, timeout=_TIMEOUT)
        if resp.status_code != 200:
            return 0.0

        results = resp.json().get("results", [])
        if not results:
            return 0.0

        # Find ATM options (strikes closest to current price)
        # Group by expiration, take nearest expiry > 5 days
        atm_ivs: list[float] = []
        today = datetime.now().date()
        for opt in results:
            details = opt.get("details", {})
            greeks = opt.get("greeks", {})
            exp_str = details.get("expiration_date", "")
            if not exp_str:
                continue
            try:
                exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
                days_to_exp = (exp_date - today).days
            except ValueError:
                continue
            if days_to_exp < 3 or days_to_exp > 15:
                continue
            # ATM = delta near ±0.5
            delta = abs(greeks.get("delta", 0.0))
            iv = opt.get("implied_volatility", 0.0)
            if 0.4 <= delta <= 0.6 and iv > 0:
                atm_ivs.append(float(iv))

        if atm_ivs:
            return round(sum(atm_ivs) / len(atm_ivs), 4)
        return 0.0
    except Exception as exc:
        logger.debug("ATM IV fetch failed for %s: %s", ticker, exc)
        return 0.0


# ---------------------------------------------------------------------------
# KL divergence
# ---------------------------------------------------------------------------

def _kl_divergence_binary(p: float, q: float) -> float:
    """
    Binary KL divergence KL(P || Q) where P = swarm, Q = market.

    KL = p*log(p/q) + (1-p)*log((1-p)/(1-q))
    """
    p = max(_MIN_PROB, min(1.0 - _MIN_PROB, p))
    q = max(_MIN_PROB, min(1.0 - _MIN_PROB, q))
    kl = p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))
    return round(max(0.0, kl), 6)


# ---------------------------------------------------------------------------
# Swarm probability inference
# ---------------------------------------------------------------------------

def _swarm_to_prob(swarm_confidence: int, swarm_signal: str) -> float:
    """
    Convert swarm confidence (0-100) and signal to P(move in signal direction).

    - bullish/bearish with conf=80 → p_move = 0.80
    - neutral → p_move = 0.50 (market-like baseline)
    """
    if swarm_signal == "neutral":
        return 0.50
    # Confidence is directional probability: clip to [0.1, 0.95]
    return max(0.10, min(0.95, swarm_confidence / 100.0))


# ---------------------------------------------------------------------------
# Main calibrator
# ---------------------------------------------------------------------------

class MarketImpliedCalibrator:
    """Adjusts Kelly size based on divergence between swarm and market-implied probabilities."""

    def calibrate(
        self,
        ticker: str,
        swarm_signal: str,
        swarm_confidence: int,
        kelly_size: float,
        api_key: str = "",
        db=None,
    ) -> tuple[float, CalibrationAdjustment]:
        """
        Apply market-gravity calibration to Kelly size.

        Returns:
            (adjusted_kelly_size, CalibrationAdjustment)
        """
        api_key = api_key or os.environ.get("POLYGON_API_KEY", "")

        # Swarm probability
        swarm_prob = _swarm_to_prob(swarm_confidence, swarm_signal)

        # Market-implied probability from ATM IV
        iv_atm = _fetch_atm_iv(ticker, api_key) if api_key else 0.0
        if iv_atm > 0:
            market_prob = _market_implied_move_prob(iv_atm)
        else:
            market_prob = 0.50  # fallback: neutral market
            logger.debug("IV unavailable for %s — using neutral market prior (0.5)", ticker)

        kl = _kl_divergence_binary(swarm_prob, market_prob)

        # Determine regime and adjustment
        if kl > _KL_HIGH_THRESHOLD:
            regime = "divergent"
            # Gravity pull: blend kelly toward market-adjusted kelly
            # Market kelly proxy: if market_prob < swarm_prob → market is less bullish → reduce size
            market_ratio = market_prob / swarm_prob if swarm_prob > 0 else 1.0
            adj = 1.0 - _GRAVITY_PULL_WEIGHT * (1.0 - min(market_ratio, 1.0))
            reasoning = (
                f"KL={kl:.3f} > {_KL_HIGH_THRESHOLD}: swarm ({swarm_prob:.2f}) "
                f"diverges from market ({market_prob:.2f}) — "
                f"gravity pull applied ({adj:.2f}× Kelly)"
            )
        elif kl < _KL_LOW_THRESHOLD:
            regime = "aligned"
            adj = 1.0 + _CONFIDENCE_BOOST
            reasoning = (
                f"KL={kl:.3f} < {_KL_LOW_THRESHOLD}: swarm aligns with market — "
                f"+10% Kelly boost"
            )
        else:
            regime = "neutral"
            adj = 1.0
            reasoning = f"KL={kl:.3f} within neutral band — no Kelly adjustment"

        adjusted_kelly = round(min(kelly_size * adj, 0.02), 4)  # hard cap 2%

        cal = CalibrationAdjustment(
            ticker=ticker,
            swarm_prob=round(swarm_prob, 4),
            market_implied_prob=round(market_prob, 4),
            kl_divergence=kl,
            regime=regime,
            kelly_adjustment=round(adj, 4),
            reasoning=reasoning,
        )

        # Persist to DB
        if db is not None:
            self._save_to_db(db, ticker, cal)

        logger.info("MarketCalibration[%s]: %s", ticker, reasoning)
        return adjusted_kelly, cal

    def _save_to_db(self, db, ticker: str, cal: CalibrationAdjustment) -> None:
        """Save calibration record to DB (extends Gap 3 CalibrationRecord table)."""
        try:
            from app.backend.database.models import CalibrationRecord
            record = CalibrationRecord(
                ticker=ticker,
                calibration_type="market_implied_kl",
                swarm_prob=cal.swarm_prob,
                market_implied_prob=cal.market_implied_prob,
                kl_divergence=cal.kl_divergence,
                regime=cal.regime,
                kelly_adjustment=cal.kelly_adjustment,
                reasoning=cal.reasoning,
                created_at=cal.timestamp,
            )
            db.add(record)
            db.commit()
        except Exception as exc:
            logger.debug("CalibrationRecord save failed: %s", exc)
            try:
                db.rollback()
            except Exception:
                pass
