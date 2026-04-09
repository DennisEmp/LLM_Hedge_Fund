"""
Tudor Jones Macro Filter — Layer 2, runs FIRST

NOT a trade generator. A conditional BLOCKER.

Rules (from Tudor Jones' macro principles):
  1. Crisis VIX (>35):  block ALL trades regardless of direction.
  2. High VIX (25-35):  block trades that go AGAINST the macro trend.
     - Macro trend = global_regime.trend (Bull / Bear / Chop / Transition)
     - "Against" = swarm signal is opposite to macro trend
  3. Low/Medium VIX:    filter does not block (returns pass).

Additional block conditions:
  - Transition regime + High VIX: too uncertain, block.
  - Swarm confidence < 40 + High/Crisis VIX: block (insufficient conviction).

Returns:
  {"block": bool, "reason": str | None}
  block=True  → strategy_selector sets active_strategy = "blocked_tudor"
  block=False → strategy_selector continues to next strategy
"""
from __future__ import annotations

_VIX_HIGH = 25.0
_VIX_CRISIS = 35.0
_MIN_CONFIDENCE_HIGH_VIX = 40


def check(state: dict) -> dict:
    """
    Evaluate whether the Tudor Macro Filter blocks the trade.

    Args:
        state: ApexState dict with global_regime and swarm_consensus.

    Returns:
        {"block": bool, "reason": str | None}
    """
    regime = state.get("global_regime", {})
    consensus = state.get("swarm_consensus", {})

    vix = regime.get("vix") or 0.0
    vix_regime = regime.get("volatility_regime", "Medium")
    trend = regime.get("trend", "Chop")
    swarm_signal = consensus.get("signal", "neutral")
    swarm_confidence = consensus.get("confidence", 0)

    # ── Rule 1: Crisis VIX → block everything ─────────────────────────────
    if vix_regime == "Crisis" or vix >= _VIX_CRISIS:
        return {
            "block": True,
            "reason": f"VIX={vix:.1f} (Crisis) — Tudor filter blocks all directional trades",
        }

    # ── Rule 2: High VIX checks ───────────────────────────────────────────
    if vix_regime == "High" or vix >= _VIX_HIGH:

        # Block trades against macro trend
        macro_direction = _trend_to_direction(trend)
        if macro_direction and swarm_signal != "neutral" and swarm_signal != macro_direction:
            return {
                "block": True,
                "reason": (
                    f"VIX={vix:.1f} (High) — trade signal '{swarm_signal}' opposes "
                    f"macro trend '{trend}' — Tudor filter blocks counter-trend trades"
                ),
            }

        # Block Transition + High VIX
        if trend == "Transition":
            return {
                "block": True,
                "reason": f"VIX={vix:.1f} (High) + Transition regime — too uncertain to trade",
            }

        # Block low-conviction signals in high VIX
        if swarm_confidence < _MIN_CONFIDENCE_HIGH_VIX:
            return {
                "block": True,
                "reason": (
                    f"VIX={vix:.1f} (High) — swarm confidence {swarm_confidence} "
                    f"below minimum {_MIN_CONFIDENCE_HIGH_VIX} required in elevated VIX"
                ),
            }

    # ── No block ──────────────────────────────────────────────────────────
    return {"block": False, "reason": None}


def _trend_to_direction(trend: str) -> str | None:
    """Map macro trend to expected trade direction."""
    if trend == "Bull":
        return "bullish"
    if trend == "Bear":
        return "bearish"
    return None  # Chop/Transition: no strong directional bias
