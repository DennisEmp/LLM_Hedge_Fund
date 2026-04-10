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


def _get_microstructure_levels(state: dict) -> dict:
    """Extract key_levels from the microstructure swarm report (Gap 5E)."""
    return (
        state.get("swarm_reports", {})
             .get("microstructure", {})
             .get("key_levels", {})
    )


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

    # Gap 5E: pull microstructure key_levels once for all adjustments
    micro = _get_microstructure_levels(state)
    book_imbalance = micro.get("book_imbalance", 0.0)
    vah_val_pos = micro.get("vah_val_position", "unknown")
    poc = micro.get("poc", 0.0)
    nearest_zone = micro.get("nearest_imbalance_zone")
    zone_side = micro.get("imbalance_zone_side", "none")

    # ── Step 0: Multi-Timeframe Hard Filter (Gap 7A) ─────────────────────────
    mtf = state.get("mtf_analysis", {})
    if mtf:
        daily_bias = mtf.get("daily_bias", "neutral")
        h4_trend = mtf.get("h4_trend", "ranging")
        mtf_aligned = mtf.get("mtf_aligned", True)  # default True if no MTF data
        swarm_dir = state.get("swarm_consensus", {}).get("signal", "neutral")

        # Hard block: if MTF alignment is against swarm direction
        if not mtf_aligned:
            logger.debug("MTF filter: daily=%s h4=%s swarm=%s — misaligned, reducing confidence",
                         daily_bias, h4_trend, swarm_dir)
            # Don't block outright — reduce strategy confidence after selection
            state = {**state, "_mtf_penalty": True}
        elif daily_bias == "neutral" or h4_trend == "ranging":
            state = {**state, "_mtf_penalty": True}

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
            # Gap 5E: use POC as target level when available
            if poc > 0:
                params["orb_poc_target"] = poc
                logger.debug("ORB: POC target set to %.4f", poc)
            if nearest_zone:
                params["nearest_imbalance_zone"] = nearest_zone
                params["imbalance_zone_side"] = zone_side
            logger.info("Strategy selected: ORB (conf=%d)", params["strategy_confidence"])
            return "orb", params

    # ── Step 3: Gap & Go ──────────────────────────────────────────────────────
    if _check_gap(state, api_key):
        params = _run_strategy("gap_go", state, api_key)
        if params.get("strategy_confidence", 0) >= _MIN_CONFIDENCE:
            if nearest_zone:
                params["nearest_imbalance_zone"] = nearest_zone
                params["imbalance_zone_side"] = zone_side
            logger.info("Strategy selected: gap_go (conf=%d)", params["strategy_confidence"])
            return "gap_go", params

    # ── Step 4: Regime-based selection ────────────────────────────────────────
    if trend in ("Bull", "Bear") and vix_regime in ("Low", "Medium"):
        # Gap 5E: Minervini requires book_imbalance > 0.2 for conviction
        if book_imbalance < 0.2 and micro:
            logger.debug(
                "Minervini: book_imbalance=%.3f < 0.2 — downgrading to VWAP reversion",
                book_imbalance,
            )
            strategy = "vwap_reversion"
        else:
            strategy = "minervini"
    else:
        strategy = "vwap_reversion"

    params = _run_strategy(strategy, state, api_key)

    # Gap 5E: VWAP reversion — only enter when price is inside value area
    if strategy == "vwap_reversion" and vah_val_pos not in ("unknown", "") and micro:
        if vah_val_pos == "above_vah":
            logger.debug("VWAP: price above VAH — reducing confidence (extended)")
            params["strategy_confidence"] = int(params.get("strategy_confidence", 50) * 0.8)
        elif vah_val_pos == "below_val":
            logger.debug("VWAP: price below VAL — reducing confidence (extended)")
            params["strategy_confidence"] = int(params.get("strategy_confidence", 50) * 0.8)

    if nearest_zone:
        params["nearest_imbalance_zone"] = nearest_zone
        params["imbalance_zone_side"] = zone_side

    # Fallback to VWAP reversion if primary fails
    if params.get("strategy_confidence", 0) < _MIN_CONFIDENCE and strategy != "vwap_reversion":
        logger.info(
            "Falling back to VWAP reversion (primary %s conf=%d)",
            strategy, params.get("strategy_confidence", 0),
        )
        params = _run_strategy("vwap_reversion", state)
        strategy = "vwap_reversion"

    if params.get("strategy_confidence", 0) < _MIN_CONFIDENCE:
        logger.info("No valid setup found (trend=%s vix=%s)", trend, vix_regime)
        return "no_setup", {
            "strategy_confidence": 0,
            "rationale": f"No qualifying setup in {trend}/{vix_regime} regime",
            "direction": "none",
        }

    # Gap 7A: MTF penalty — reduce confidence if timeframes misaligned
    if state.get("_mtf_penalty"):
        orig_conf = params.get("strategy_confidence", 0)
        params["strategy_confidence"] = int(orig_conf * 0.75)
        params["mtf_penalty_applied"] = True
        logger.debug("MTF penalty applied: conf %d → %d", orig_conf, params["strategy_confidence"])
        if params["strategy_confidence"] < _MIN_CONFIDENCE:
            logger.info("MTF penalty reduced confidence below minimum — no_setup")
            return "no_setup", {
                "strategy_confidence": 0,
                "rationale": f"MTF misalignment (daily={mtf.get('daily_bias','?')} h4={mtf.get('h4_trend','?')})",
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
