"""
Layer 2 — Strategy Selector

Decision tree:

  1. Tudor Macro Filter (runs first in High/Crisis VIX)
     → block? → active_strategy = "blocked_tudor", strategy_confidence = 0

  2. ORB window? (10:00-12:00 ET)
     → if clear breakout → run ORB strategy

  3. Gap ≥ 3%? (check market open vs yesterday's close)
     → run Gap & Go strategy

  4. Regime-based selection:
     - Bull / Bear   + Low/Medium VIX → Minervini SEPA
     - Chop          + any VIX        → VWAP Reversion
     - Transition    + Low/Medium VIX → VWAP Reversion
     - High VIX (not blocked)         → VWAP Reversion (safer in chop)

  5. Strategy returns confidence = 0 (setup invalid)?
     → fallback to VWAP Reversion
     → fallback to VWAP Reversion also returns 0? → active_strategy = "no_setup"

Minimum strategy_confidence to proceed: 40.
Below this threshold → active_strategy = "no_setup" (Layer 3 still runs but has weak input).

LangGraph node: `run_strategy_selector_node(state) -> dict`
"""
from __future__ import annotations

import logging
import os
from datetime import datetime

logger = logging.getLogger(__name__)

_MIN_CONFIDENCE = 40   # below this → no_setup


def _get_api_key(state: dict) -> str:
    api_keys = state.get("api_keys") or {}
    return api_keys.get("POLYGON_API_KEY") or os.environ.get("POLYGON_API_KEY", "")


# ─── Strategy execution helpers ───────────────────────────────────────────────

def _run_strategy(name: str, state: dict, api_key: str) -> dict:
    """Import and call the appropriate strategy module. Returns strategy_params."""
    try:
        if name == "minervini":
            from src.apex.layer2.strategies.minervini import compute
            return compute(state, api_key)
        if name == "gap_go":
            from src.apex.layer2.strategies.gap_go import compute
            return compute(state, api_key)
        if name == "vwap_reversion":
            from src.apex.layer2.strategies.vwap_reversion import compute
            return compute(state)
        if name == "orb":
            from src.apex.layer2.strategies.orb import compute
            return compute(state, api_key)
    except Exception as e:
        logger.error("Strategy %s failed: %s", name, e)
    return {"strategy_confidence": 0, "rationale": f"Strategy {name} failed"}


def _check_gap(state: dict, api_key: str) -> bool:
    """Quick check: is there a qualifying gap?"""
    try:
        from src.apex.layer2.strategies.gap_go import check_gap
        return check_gap(state, api_key)["valid"]
    except Exception:
        return False


def _is_orb_window(state: dict) -> bool:
    from src.apex.layer2.strategies.orb import is_orb_window
    return is_orb_window(state.get("current_time", "12:00"))


# ─── Selection logic ──────────────────────────────────────────────────────────

def select_and_compute(state: dict) -> tuple[str, dict]:
    """
    Run the strategy selection decision tree.

    Returns (strategy_name, strategy_params_dict).
    """
    api_key = _get_api_key(state)
    regime = state.get("global_regime", {})
    trend = regime.get("trend", "Chop")
    vix_regime = regime.get("volatility_regime", "Medium")
    consensus = state.get("swarm_consensus", {})

    # ── Step 1: Tudor Macro Filter ────────────────────────────────────────────
    if vix_regime in ("High", "Crisis"):
        from src.apex.layer2.strategies.tudor_filter import check
        tudor = check(state)
        if tudor["block"]:
            logger.info("Tudor filter BLOCKED: %s", tudor["reason"])
            return "blocked_tudor", {
                "strategy_confidence": 0,
                "rationale": tudor["reason"],
                "direction": "none",
            }

    # ── Step 2: ORB window ────────────────────────────────────────────────────
    if _is_orb_window(state):
        params = _run_strategy("orb", state, api_key)
        if params.get("strategy_confidence", 0) >= _MIN_CONFIDENCE:
            logger.info("Strategy selected: ORB (conf=%d)", params["strategy_confidence"])
            return "orb", params

    # ── Step 3: Gap & Go ──────────────────────────────────────────────────────
    if _check_gap(state, api_key):
        params = _run_strategy("gap_go", state, api_key)
        if params.get("strategy_confidence", 0) >= _MIN_CONFIDENCE:
            logger.info("Strategy selected: gap_go (conf=%d)", params["strategy_confidence"])
            return "gap_go", params

    # ── Step 4: Regime-based selection ────────────────────────────────────────
    if trend in ("Bull", "Bear") and vix_regime in ("Low", "Medium"):
        strategy = "minervini"
    else:
        strategy = "vwap_reversion"

    params = _run_strategy(strategy, state, api_key)

    # Fallback to VWAP reversion if primary fails
    if params.get("strategy_confidence", 0) < _MIN_CONFIDENCE and strategy != "vwap_reversion":
        logger.info("Falling back to VWAP reversion (primary %s conf=%d)", strategy, params.get("strategy_confidence", 0))
        params = _run_strategy("vwap_reversion", state)
        strategy = "vwap_reversion"

    if params.get("strategy_confidence", 0) < _MIN_CONFIDENCE:
        logger.info("No valid setup found (trend=%s vix=%s)", trend, vix_regime)
        return "no_setup", {
            "strategy_confidence": 0,
            "rationale": f"No qualifying setup in {trend}/{vix_regime} regime",
            "direction": "none",
        }

    logger.info("Strategy selected: %s (conf=%d)", strategy, params["strategy_confidence"])
    return strategy, params


# ─── LangGraph node ───────────────────────────────────────────────────────────

def run_strategy_selector_node(state: dict) -> dict:
    """
    Layer 2 LangGraph node.
    Synchronous — no I/O except targeted Polygon calls inside strategy modules.
    """
    strategy_name, strategy_params = select_and_compute(state)

    logger.info(
        "Layer 2 result: strategy=%s conf=%d dir=%s",
        strategy_name,
        strategy_params.get("strategy_confidence", 0),
        strategy_params.get("direction", "?"),
    )

    return {
        "active_strategy": strategy_name,
        "strategy_params": strategy_params,
    }
