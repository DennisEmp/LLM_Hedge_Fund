"""
Layer 7 — Reflective Agent

Two responsibilities:

A) PRE-TRADE (LangGraph node — run_memory_preload_node):
   - Query ChromaDB for similar past trades before the debate
   - Inject results into state["similar_trades"] and state["memory_context"]
   - This context is consumed by Layer 3 Debate Chamber

B) POST-TRADE (called from apex_service after trade closes):
   - Claude Sonnet reflects on the completed trade
   - Updates SwarmAgentWeight accuracy for agents that contributed
   - Adds the trade to ChromaDB vector memory
   - Records the reflection in ApexSignal for audit

No LLM calls during the pre-trade preload (pure retrieval).
One LLM call (claude-sonnet-4-6) during post-trade reflection.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

_MODEL = "claude-sonnet-4-6"
_MAX_TOKENS = 500


# ─── Pre-trade memory preload (LangGraph node) ────────────────────────────────

def run_memory_preload_node(state: dict) -> dict:
    """
    Layer 7 pre-trade node — retrieves similar past trades before the debate.

    Injects into state:
      similar_trades  — list of ChromaDB result dicts
      memory_context  — formatted text block for debate brief
    """
    from src.apex.layer7.vector_memory import get_vector_memory

    regime = state.get("global_regime", {})
    strategy = state.get("active_strategy", "unknown")
    ticker = state.get("ticker", "")
    consensus = state.get("swarm_consensus", {})

    description = (
        f"ticker={ticker}, signal={consensus.get('signal','?')}, "
        f"conf={consensus.get('confidence',0)}"
    )

    mem = get_vector_memory()
    similar = mem.query_similar(regime, strategy, description, k=3)
    context = mem.format_memory_context(similar)

    if similar:
        logger.info("Memory preload: found %d similar trades for %s/%s", len(similar), ticker, strategy)
    else:
        logger.info("Memory preload: no similar trades found yet")

    return {
        "similar_trades": similar,
        "memory_context": context,
    }


# ─── Post-trade reflection ─────────────────────────────────────────────────────

def reflect_on_trade(
    apex_signal: dict,
    trade: dict,
    db,
    api_key: str = "",
) -> dict:
    """
    Called after a trade closes (from apex_service).

    Args:
        apex_signal:  the full ApexSignal record (all layer outputs)
        trade:        closed trade data {ticker, direction, strategy, pnl_pct,
                                         entry, exit, outcome, trade_date, ...}
        db:           SQLAlchemy session
        api_key:      Anthropic API key

    Returns reflection dict saved to ApexSignal and ChromaDB.
    """
    ticker = trade.get("ticker", "?")
    strategy = trade.get("strategy", "?")
    pnl_pct = float(trade.get("pnl_pct", 0.0))
    outcome = "win" if pnl_pct > 0.001 else ("loss" if pnl_pct < -0.001 else "break_even")

    # ── LLM reflection ────────────────────────────────────────────────────────
    reflection = _call_reflection(apex_signal, trade, outcome, api_key)

    # ── Update swarm agent weights ────────────────────────────────────────────
    if db is not None:
        _update_agent_weights(db, apex_signal, trade, outcome, reflection)

    # ── Add to vector memory ──────────────────────────────────────────────────
    _add_to_memory(apex_signal, trade, outcome, reflection)

    logger.info(
        "Reflection complete: %s %s %s | outcome=%s pnl=%.2f%%",
        ticker, strategy, trade.get("direction","?"), outcome, pnl_pct * 100
    )
    return reflection


# ─── LLM reflection call ──────────────────────────────────────────────────────

def _call_reflection(apex_signal: dict, trade: dict, outcome: str, api_key: str) -> dict:
    """
    Ask Claude Sonnet to reflect on a completed trade and identify learning points.
    """
    prompt = _build_reflection_prompt(apex_signal, trade, outcome)
    fallback = {
        "outcome": outcome,
        "what_worked": "Analysis unavailable",
        "what_failed": "Analysis unavailable",
        "agent_accuracy": {},
        "key_lesson": "Reflection LLM unavailable",
        "weight_adjustments": {},
    }

    try:
        from anthropic import Anthropic
        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            return fallback
        client = Anthropic(api_key=key)
        resp = client.messages.create(
            model=_MODEL,
            max_tokens=_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = resp.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1].lstrip("json").strip()
        parsed = json.loads(raw)
        return parsed
    except Exception as e:
        logger.error("Reflection LLM call failed: %s", e)
        return fallback


def _build_reflection_prompt(apex_signal: dict, trade: dict, outcome: str) -> str:
    pnl = float(trade.get("pnl_pct", 0.0))
    swarm = apex_signal.get("swarm_consensus", {})
    verdict = apex_signal.get("debate_verdict", {})
    risk = apex_signal.get("risk_assessment", {}).get("fund_manager", {})
    drl = apex_signal.get("drl_signal", {})

    agent_signals = {}
    for agent, rep in apex_signal.get("swarm_reports", {}).items():
        if isinstance(rep, dict):
            agent_signals[agent] = {"signal": rep.get("signal","?"), "confidence": rep.get("confidence",0)}

    return f"""You are reviewing a completed trade to extract learning points.

TRADE SUMMARY:
  Ticker: {trade.get('ticker','?')} | Direction: {trade.get('direction','?')} | Strategy: {trade.get('strategy','?')}
  Entry: {trade.get('entry','?')} | Exit: {trade.get('exit','?')}
  P&L: {pnl*100:+.2f}% | Outcome: {outcome.upper()}
  Exit reason: {trade.get('exit_reason','?')}

SYSTEM SIGNALS AT DECISION TIME:
  Swarm consensus: {swarm.get('signal','?')} (conf={swarm.get('confidence',0)})
  Agent signals: {json.dumps(agent_signals, indent=2)}
  Debate verdict: {verdict.get('verdict','?')} (conf={verdict.get('confidence',0)})
    Deciding factor: {verdict.get('deciding_factor','')}
  Fund manager: proceed={risk.get('proceed','?')}, size={risk.get('final_size',0)*100:.1f}%
  DRL action: {drl.get('action_label','?')} (conf={drl.get('confidence',0):.2f}, deferred={drl.get('deferred',False)})

Analyse this trade result. For each swarm agent, assess whether their signal contributed to a CORRECT or INCORRECT decision.

Respond in JSON only:
{{
  "outcome": "{outcome}",
  "what_worked": "<what signal/analysis was most predictive>",
  "what_failed": "<what signal/analysis misled the system>",
  "key_lesson": "<single most actionable learning point>",
  "agent_accuracy": {{
    "macro": "correct" | "incorrect" | "neutral",
    "catalyst": "correct" | "incorrect" | "neutral",
    "sentiment": "correct" | "incorrect" | "neutral",
    "technical": "correct" | "incorrect" | "neutral",
    "options_flow": "correct" | "incorrect" | "neutral",
    "microstructure": "correct" | "incorrect" | "neutral"
  }},
  "weight_adjustments": {{
    "macro": <float -0.1 to +0.1>,
    "catalyst": <float>,
    "sentiment": <float>,
    "technical": <float>,
    "options_flow": <float>,
    "microstructure": <float>
  }},
  "drl_was_right": true | false
}}"""


# ─── Agent weight updates ─────────────────────────────────────────────────────

def _update_agent_weights(db, apex_signal: dict, trade: dict, outcome: str, reflection: dict):
    """
    Update SwarmAgentWeight accuracy and weight based on reflection.
    Bayesian update: smooth weight adjustments bounded to [0.1, 3.0].
    """
    try:
        from app.backend.database.models import SwarmAgentWeight
        regime = apex_signal.get("global_regime", {})
        trend = regime.get("trend", "")
        vol = regime.get("volatility_regime", "")
        regime_key = f"{trend}_{vol}" if trend else None

        agent_acc = reflection.get("agent_accuracy", {})
        weight_adj = reflection.get("weight_adjustments", {})
        is_win = outcome == "win"

        for agent_name in ("macro", "catalyst", "sentiment", "technical", "options_flow", "microstructure"):
            try:
                # Find or create weight record
                row = db.query(SwarmAgentWeight).filter(
                    SwarmAgentWeight.agent_name == agent_name,
                    SwarmAgentWeight.regime == regime_key,
                ).first()

                if row is None:
                    row = SwarmAgentWeight(
                        agent_name=agent_name,
                        regime=regime_key,
                        weight=1.0,
                        accuracy=0.5,
                        sample_count=0,
                        last_correct=0,
                        last_total=0,
                    )
                    db.add(row)

                # Bayesian accuracy update
                acc_label = agent_acc.get(agent_name, "neutral")
                if acc_label == "correct":
                    row.last_correct = (row.last_correct or 0) + 1
                if acc_label != "neutral":
                    row.last_total = (row.last_total or 0) + 1

                if (row.last_total or 0) > 0:
                    row.accuracy = round(row.last_correct / row.last_total, 3)

                row.sample_count = (row.sample_count or 0) + 1

                # Weight adjustment (bounded)
                adj = float(weight_adj.get(agent_name, 0.0))
                adj = max(-0.1, min(0.1, adj))  # clamp
                new_weight = max(0.1, min(3.0, (row.weight or 1.0) + adj))
                row.weight = round(new_weight, 3)

            except Exception as e:
                logger.warning("Weight update for %s failed: %s", agent_name, e)

        db.commit()

    except Exception as e:
        logger.error("Agent weight update failed: %s", e)


# ─── Add to vector memory ─────────────────────────────────────────────────────

def _add_to_memory(apex_signal: dict, trade: dict, outcome: str, reflection: dict):
    """Add the completed trade to ChromaDB with reflection context."""
    try:
        from src.apex.layer7.vector_memory import get_vector_memory

        regime = apex_signal.get("global_regime", {})
        verdict = apex_signal.get("debate_verdict", {})

        trade_record = {
            "apex_trade_id": str(trade.get("apex_trade_id", trade.get("trade_date", "unknown"))),
            "ticker": trade.get("ticker", ""),
            "direction": trade.get("direction", ""),
            "strategy": trade.get("strategy", ""),
            "trend": regime.get("trend", ""),
            "volatility_regime": regime.get("volatility_regime", ""),
            "vix": regime.get("vix", 0.0),
            "rr_ratio": trade.get("rr_ratio", 0.0),
            "pnl_pct": float(trade.get("pnl_pct", 0.0)),
            "debate_verdict": verdict.get("verdict", ""),
            "debate_confidence": verdict.get("confidence", 0),
            "trade_date": str(trade.get("trade_date", "")),
            "debate_summary": reflection.get("key_lesson", ""),
        }

        mem = get_vector_memory()
        mem.add_trade(trade_record)

    except Exception as e:
        logger.error("Add to vector memory failed: %s", e)
