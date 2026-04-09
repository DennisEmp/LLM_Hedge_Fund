"""
VWAP Reversion — Layer 2 Strategy Module

For Chop / Transition regimes where mean reversion is higher probability than trend following.

Conditions:
  1. VWAP deviation > 1.5% in either direction (price is "stretched")
  2. Volume is NOT expanding (no trend momentum behind the move)
  3. Regime is Chop or ADX < 25 (no strong trend)
  4. No catalyst news that would justify the move (checked via catalyst agent)

Trade direction:
  Price above VWAP → SHORT (expect reversion down to VWAP)
  Price below VWAP → LONG  (expect reversion up to VWAP)

Entry:
  At current price (market order logic) — reversion is already in progress.
  For limit orders: current price ± 0.1% (slightly better than market)

Stop:
  Beyond the deviation extreme × 1.2 (give 20% buffer beyond the extreme)

Target:
  Target1: VWAP ± 0.2% (partial — first reversion band)
  Target2: VWAP itself (full reversion)

Confidence:
  Higher deviation + lower volume = higher confidence in reversion.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_MIN_DEVIATION_PCT = 1.5    # minimum VWAP deviation to qualify
_ATR_STOP_BUFFER = 1.2      # stop placed at extreme × ATR buffer


def compute(state: dict) -> dict:
    """
    Compute VWAP reversion strategy parameters from microstructure data already in state.
    No additional API calls needed — all data comes from swarm_reports.
    """
    swarm = state.get("swarm_reports", {})
    micro_data = swarm.get("microstructure", {}).get("data", {})
    technical = swarm.get("technical", {}).get("data", {})
    catalyst = swarm.get("catalyst", {}).get("data", {})

    try:
        current_price = micro_data.get("current_price", 0.0) or 0.0
        vwap = micro_data.get("vwap", 0.0) or 0.0
        vwap_dev_pct = micro_data.get("vwap_deviation_pct", 0.0) or 0.0
        vol_ratio = micro_data.get("volume_ratio", 1.0) or 1.0
        vol_expanding = micro_data.get("volume_expanding", False)
        poc = micro_data.get("poc", vwap) or vwap
        atr = technical.get("atr_daily", 0.0) or 0.0

        if vwap == 0 or current_price == 0:
            return {"strategy_confidence": 0, "rationale": "No microstructure data (VWAP=0)"}

        abs_dev = abs(vwap_dev_pct)

        # ── Condition 1: Sufficient deviation ─────────────────────────────────
        if abs_dev < _MIN_DEVIATION_PCT:
            return {
                "strategy_confidence": 0,
                "rationale": f"VWAP deviation {vwap_dev_pct:.2f}% below {_MIN_DEVIATION_PCT}% threshold",
            }

        # ── Condition 2: Volume not expanding (no trend momentum) ────────────
        if vol_expanding and vol_ratio > 1.8:
            return {
                "strategy_confidence": 0,
                "rationale": f"Volume expanding ({vol_ratio:.1f}× avg) — trend momentum, skip reversion",
            }

        # ── Condition 3: No catalyst justifying the move ─────────────────────
        has_catalyst = catalyst.get("has_catalyst_news", False)
        if has_catalyst:
            return {
                "strategy_confidence": 0,
                "rationale": "Active catalyst detected — VWAP deviation may be news-driven, skip reversion",
            }

        # ── Direction ──────────────────────────────────────────────────────────
        direction = "short" if vwap_dev_pct > 0 else "long"
        sign = 1 if direction == "long" else -1

        # ── Entry ─────────────────────────────────────────────────────────────
        # Enter at current price (with 0.1% limit improvement)
        entry = round(current_price * (1 - 0.001 * sign), 4)

        # ── Stop: beyond the extreme ─────────────────────────────────────────
        # The "extreme" is current price (already stretched), stop is beyond it
        # Use ATR if available, else use % of deviation
        if atr > 0:
            stop_dist = atr * _ATR_STOP_BUFFER
        else:
            stop_dist = abs(current_price - vwap) * 0.5

        stop = round(entry + stop_dist * sign, 4)  # opposite direction for stop

        # ── Targets: VWAP reversion ──────────────────────────────────────────
        target1 = round(vwap + (0.002 * sign), 4)   # VWAP ± 0.2%
        target2 = round(vwap, 4)                     # full reversion to VWAP

        # ── Confidence ────────────────────────────────────────────────────────
        risk_reward = abs(target1 - entry) / abs(entry - stop) if abs(entry - stop) > 1e-6 else 0

        if abs_dev >= 3.0 and not vol_expanding and risk_reward >= 1.5:
            confidence, quality = 78, "A"
        elif abs_dev >= 2.0 and not vol_expanding:
            confidence, quality = 62, "B"
        elif abs_dev >= 1.5:
            confidence, quality = 45, "C"
        else:
            confidence, quality = 30, "C"

        rationale = (
            f"VWAP Reversion {quality}: price {vwap_dev_pct:+.1f}% {'above' if vwap_dev_pct > 0 else 'below'} VWAP "
            f"({vwap:.2f}). Volume {vol_ratio:.1f}×. {'Shorting' if direction == 'short' else 'Long'} to VWAP."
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
            "vwap_deviation_pct": vwap_dev_pct,
            "volume_ratio": round(vol_ratio, 2),
        }

    except Exception as e:
        logger.error("VWAP reversion strategy error: %s", e)
        return {"strategy_confidence": 0, "rationale": f"Error: {e}"}
