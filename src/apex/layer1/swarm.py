"""
Layer 1 — Swarm Orchestrator + Consensus

Responsibilities:
  1. Run all 7 agents in parallel (asyncio.gather)
  2. If any agent fails/times out, use a neutral stub (system keeps running)
  3. Load per-agent weights from SwarmAgentWeight DB table
  4. Compute weighted consensus → swarm_consensus field
  5. Return merged swarm_reports + swarm_consensus for the APEX state

LangGraph node: `run_swarm_node(state: ApexState) -> dict`
  Called by the APEX graph as a single node that internally parallelises.

Agent timeout: 20 seconds per agent (enforced via asyncio.wait_for).
Total Layer 1 budget: ~25 seconds (agents run in parallel).
"""
from __future__ import annotations

import asyncio
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ─── Agent registry ───────────────────────────────────────────────────────────
# Maps agent key → async run(state) function
# Lazy import to avoid circular deps at module load time

_AGENTS = {
    "macro":             "src.apex.layer1.macro_agent",
    "catalyst":          "src.apex.layer1.catalyst_agent",
    "sentiment":         "src.apex.layer1.sentiment_agent",
    "technical":         "src.apex.layer1.technical_agent",
    "options_flow":      "src.apex.layer1.options_flow_agent",
    "microstructure":    "src.apex.layer1.microstructure_agent",
    "social_sentiment":  "src.apex.layer1.social_sentiment_agent",   # Gap 5D
}

_AGENT_TIMEOUT_SECS = 25   # per agent
_SIGNAL_TO_SCORE = {"bullish": 1, "neutral": 0, "bearish": -1}


# ─── Weight loading ───────────────────────────────────────────────────────────

def _load_weights(db, regime: str) -> dict[str, float]:
    """
    Load agent weights from DB for the current regime.
    Falls back to regime-agnostic weights, then to 1.0 defaults.
    """
    default = {k: 1.0 for k in _AGENTS}
    if db is None:
        return default

    try:
        from app.backend.database.models import SwarmAgentWeight
        # Prefer regime-specific weights
        rows = db.query(SwarmAgentWeight).filter(
            SwarmAgentWeight.regime == regime,
            SwarmAgentWeight.sample_count >= 5,
        ).all()
        if not rows:
            # Fall back to global (regime=None)
            rows = db.query(SwarmAgentWeight).filter(
                SwarmAgentWeight.regime == None,
                SwarmAgentWeight.sample_count >= 5,
            ).all()

        weights = dict(default)
        for r in rows:
            if r.agent_name in weights:
                weights[r.agent_name] = float(r.weight)
        return weights
    except Exception as e:
        logger.warning("Could not load swarm weights: %s", e)
        return default


# ─── Single agent runner ─────────────────────────────────────────────────────

async def _run_agent(agent_key: str, module_path: str, state: dict) -> tuple[str, dict]:
    """
    Import and run one agent with a timeout.
    Returns (agent_key, report_dict).
    On any failure, returns a neutral stub.
    """
    try:
        import importlib
        mod = importlib.import_module(module_path)
        report = await asyncio.wait_for(mod.run(state), timeout=_AGENT_TIMEOUT_SECS)
        logger.debug("Swarm agent %s → signal=%s conf=%s",
                     agent_key,
                     report.get("swarm_reports", {}).get(agent_key, {}).get("signal", "?"),
                     report.get("swarm_reports", {}).get(agent_key, {}).get("confidence", "?"))
        # Each agent returns {"swarm_reports": {agent_key: {...}}}
        return agent_key, report.get("swarm_reports", {}).get(agent_key, _neutral_stub(agent_key))
    except asyncio.TimeoutError:
        logger.warning("Swarm agent %s timed out after %ds", agent_key, _AGENT_TIMEOUT_SECS)
        return agent_key, _neutral_stub(agent_key, reason="timeout")
    except Exception as e:
        logger.error("Swarm agent %s failed: %s", agent_key, e)
        return agent_key, _neutral_stub(agent_key, reason=str(e))


def _neutral_stub(agent_key: str, reason: str = "unavailable") -> dict:
    return {
        "signal": "neutral",
        "confidence": 0,
        "key_observations": [f"Agent unavailable: {reason}"],
        "data": {},
    }


# ─── Consensus computation ────────────────────────────────────────────────────

def _compute_consensus(reports: dict[str, dict], weights: dict[str, float]) -> dict:
    """
    Weighted vote across all agent reports.

    Each agent contributes:  weight × score  (score: bullish=+1, neutral=0, bearish=-1)
    Confidence is used to scale the weight further.

    Returns swarm_consensus dict.
    """
    total_weight = 0.0
    weighted_sum = 0.0
    count = {"bullish": 0, "bearish": 0, "neutral": 0}
    agent_contributions = {}

    for agent_key, report in reports.items():
        signal = report.get("signal", "neutral")
        confidence = report.get("confidence", 0) / 100.0   # 0-1
        weight = weights.get(agent_key, 1.0)

        # Agents with 0 confidence don't vote
        effective_weight = weight * confidence
        score = _SIGNAL_TO_SCORE.get(signal, 0) * effective_weight

        weighted_sum += score
        total_weight += effective_weight
        count[signal] = count.get(signal, 0) + 1

        agent_contributions[agent_key] = {
            "signal": signal,
            "confidence": report.get("confidence", 0),
            "weight": round(weight, 3),
            "effective_weight": round(effective_weight, 3),
            "contribution": round(score, 4),
        }

    if total_weight < 1e-9:
        return {
            "signal": "neutral",
            "confidence": 0,
            "weighted_score": 0.0,
            "bullish_count": count["bullish"],
            "bearish_count": count["bearish"],
            "neutral_count": count["neutral"],
            "agent_contributions": agent_contributions,
        }

    normalised_score = weighted_sum / total_weight   # -1 to +1
    abs_score = abs(normalised_score)

    # Thresholds: require at least 0.25 to signal (not just a whisper)
    if normalised_score >= 0.25:
        signal = "bullish"
    elif normalised_score <= -0.25:
        signal = "bearish"
    else:
        signal = "neutral"

    # Confidence: scales with score magnitude and number of agreeing agents
    agreement_bonus = max(count["bullish"] if signal == "bullish" else count["bearish"], 0) * 3
    base_confidence = int(abs_score * 70)
    confidence = min(base_confidence + agreement_bonus, 95)
    if signal == "neutral":
        confidence = max(confidence, 20)

    return {
        "signal": signal,
        "confidence": confidence,
        "weighted_score": round(normalised_score, 4),
        "bullish_count": count["bullish"],
        "bearish_count": count["bearish"],
        "neutral_count": count["neutral"],
        "agent_weights_used": weights,
        "agent_contributions": agent_contributions,
    }


# ─── LangGraph node ───────────────────────────────────────────────────────────

async def run_swarm_node(state: dict) -> dict:
    """
    APEX Layer 1 LangGraph node.

    Runs all 6 agents in parallel, computes weighted consensus,
    and returns state updates for swarm_reports + swarm_consensus.
    """
    db = state.get("_db")          # injected by apex_service if available
    regime = state.get("global_regime", {}).get("trend", "unknown")

    weights = _load_weights(db, regime)

    # ── Parallel agent execution ──────────────────────────────────────────────
    tasks = [
        _run_agent(key, module, state)
        for key, module in _AGENTS.items()
    ]
    results = await asyncio.gather(*tasks, return_exceptions=False)

    # Merge all agent reports
    all_reports: dict[str, dict] = {}
    for agent_key, report in results:
        all_reports[agent_key] = report

    # ── Weighted consensus ────────────────────────────────────────────────────
    consensus = _compute_consensus(all_reports, weights)

    logger.info(
        "Swarm consensus: %s (conf=%d) | B:%d N:%d Be:%d | score=%.3f",
        consensus["signal"],
        consensus["confidence"],
        consensus["bullish_count"],
        consensus["neutral_count"],
        consensus["bearish_count"],
        consensus["weighted_score"],
    )

    # ── Gap 6C: Ensemble disagreement score ──────────────────────────────────
    from src.utils.ensemble import compute_disagreement
    disagreement = compute_disagreement(all_reports)
    logger.info("Ensemble disagreement score: %.3f", disagreement)

    return {
        "swarm_reports": all_reports,
        "swarm_consensus": consensus,
        "ensemble_disagreement_score": disagreement,
    }
