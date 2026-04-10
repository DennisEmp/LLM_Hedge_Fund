"""
APEX Full LangGraph

Assembles all 8 layers into a single StateGraph.

Execution order:
  memory_preload   (L7 pre-trade: retrieves similar trades from ChromaDB)
    ↓
  global_regime    (L0: market regime detection — skipped if fresh cache available)
    ↓
  futures_context  (Gap 7B: ES/NQ/CL/GC — enriches global_regime with overnight bias)
    ↓
  crypto_regime    (Gap 7C: BTC/ETH regime via CCXT — 24/7 crypto context)
    ↓
  mtf_analysis     (Gap 7A: Daily + 4H trend — hard filter for strategy_select)
    ↓
  analyst_swarm    (L1: 7 agents in parallel → weighted consensus)
    ↓
  strategy_select  (L2: strategy selection + Tudor macro filter + MTF penalty)
    ↓
  debate_chamber   (L3: Bull/Bear 2-round debate → verdict)
    ↓
  trader_agent     (L4: gates + Kelly sizing + KL calibration)
    ↓
  multi_asset      (Gap 7D: portfolio heat / budget gate / correlation stress)
    ↓
  risk_team        (L5: 3 risk perspectives + fund manager + correlation check)
    ↓
  drl_engine       (L6: PPO inference → action signal)
    ↓
  final_decision   (aggregation node — no LLM)

State: ApexState (see src/apex/state.py)
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from langgraph.graph import StateGraph, END

from src.apex.state import ApexState

logger = logging.getLogger(__name__)


# ─── Import layer nodes ───────────────────────────────────────────────────────

def _import_nodes():
    """Lazily import all layer nodes (avoids circular import at module load)."""
    from src.apex.layer0.global_regime import run_regime_node
    from src.apex.layer0.futures_node import run_futures_context_node    # Gap 7B
    from src.apex.layer0.crypto_node import run_crypto_regime_node       # Gap 7C
    from src.apex.layer0.mtf_node import run_mtf_node                    # Gap 7A
    from src.apex.layer1.swarm import run_swarm_node
    from src.apex.layer2.strategy_selector import run_strategy_selector_node
    from src.apex.layer3.debate_chamber import run_debate_chamber_node
    from src.apex.layer4.trader_agent import run_trader_agent_node
    from src.apex.layer5.risk_team import run_risk_team_node
    from src.apex.layer6.drl_engine import run_drl_engine_node
    from src.apex.layer7.reflective_agent import run_memory_preload_node
    from src.agents.multi_asset_portfolio import run_multi_asset_node    # Gap 7D
    return {
        "memory_preload": run_memory_preload_node,
        "global_regime": run_regime_node,
        "futures_context": run_futures_context_node,
        "crypto_regime": run_crypto_regime_node,
        "mtf_analysis": run_mtf_node,
        "analyst_swarm": run_swarm_node,
        "strategy_select": run_strategy_selector_node,
        "debate_chamber": run_debate_chamber_node,
        "trader_agent": run_trader_agent_node,
        "multi_asset": run_multi_asset_node,
        "risk_team": run_risk_team_node,
        "drl_engine": run_drl_engine_node,
    }


# ─── Final decision aggregation node ─────────────────────────────────────────

def _final_decision_node(state: dict) -> dict:
    """
    Pure aggregation — no LLM.

    Merges signals from Layers 4-6 into the definitive final_decision:
      - If trade_proposal blocked → final_decision.proceed = False
      - If risk_assessment blocked → final_decision.proceed = False
      - DRL action is advisory: only overrides to skip if action=0 AND confidence>0.75
      - Final size = fund_manager.final_size (already risk-adjusted)
    """
    proposal = state.get("trade_proposal", {})
    risk = state.get("risk_assessment", {})
    drl = state.get("drl_signal", {})
    fm = risk.get("fund_manager", {})

    if not proposal.get("proceed", False):
        return {
            "final_decision": {
                "proceed": False,
                "direction": proposal.get("direction", "none"),
                "final_size": 0.0,
                "entry": None,
                "stop": None,
                "target1": None,
                "target2": None,
                "block_reason": proposal.get("block_reason", "Blocked at Layer 4"),
                "drl_action": drl.get("action_label", "skip"),
                "drl_confidence": drl.get("confidence", 0.0),
            }
        }

    if not fm.get("proceed", False):
        return {
            "final_decision": {
                "proceed": False,
                "direction": proposal.get("direction", "none"),
                "final_size": 0.0,
                "entry": None,
                "stop": None,
                "target1": None,
                "target2": None,
                "block_reason": fm.get("reasoning", "Blocked at Layer 5"),
                "drl_action": drl.get("action_label", "skip"),
                "drl_confidence": drl.get("confidence", 0.0),
            }
        }

    # DRL override: only skip if action=0 AND high confidence AND not deferred
    drl_action = drl.get("action")
    drl_conf = float(drl.get("confidence", 0.0))
    drl_deferred = drl.get("deferred", True)

    if drl_action == 0 and drl_conf >= 0.75 and not drl_deferred:
        logger.info("DRL skipping trade with confidence=%.2f", drl_conf)
        return {
            "final_decision": {
                "proceed": False,
                "direction": proposal.get("direction"),
                "final_size": 0.0,
                "entry": proposal.get("entry"),
                "stop": proposal.get("stop"),
                "target1": proposal.get("target1"),
                "target2": proposal.get("target2"),
                "block_reason": f"DRL skip (conf={drl_conf:.2f})",
                "drl_action": "skip",
                "drl_confidence": drl_conf,
            }
        }

    final_size = float(fm.get("final_size", proposal.get("kelly_size", 0.01)))

    return {
        "final_decision": {
            "proceed": True,
            "direction": proposal.get("direction"),
            "final_size": round(min(final_size, 0.02), 4),
            "entry": proposal.get("entry"),
            "stop": proposal.get("stop"),
            "target1": proposal.get("target1"),
            "target2": proposal.get("target2"),
            "block_reason": None,
            "drl_action": drl.get("action_label", "unknown"),
            "drl_confidence": drl_conf,
            "risk_dominant_view": fm.get("dominant_view"),
            "debate_verdict": state.get("debate_verdict", {}).get("verdict"),
            "debate_confidence": state.get("debate_verdict", {}).get("confidence"),
        }
    }


# ─── Timing wrapper ───────────────────────────────────────────────────────────

def _timed(name: str, fn, state: dict) -> dict:
    t0 = time.perf_counter()
    result = fn(state)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    logger.info("[APEX] %-20s completed in %dms", name, elapsed_ms)
    # Attach timing to metadata
    meta = result.get("metadata", {})
    meta[f"{name}_ms"] = elapsed_ms
    result["metadata"] = meta
    return result


# ─── Graph factory ────────────────────────────────────────────────────────────

def build_apex_graph() -> StateGraph:
    """
    Build and compile the full APEX LangGraph.

    Each layer node is a synchronous function (async layers are awaited in
    the async wrapper in apex_service.py).
    """
    nodes = _import_nodes()

    builder = StateGraph(ApexState)

    # Register all nodes
    for name, fn in nodes.items():
        builder.add_node(name, fn)
    builder.add_node("final_decision", _final_decision_node)

    # Wire edges (sequential pipeline)
    builder.set_entry_point("memory_preload")
    builder.add_edge("memory_preload", "global_regime")
    # Gap 7B/7C/7A: L0 enrichment chain
    builder.add_edge("global_regime", "futures_context")
    builder.add_edge("futures_context", "crypto_regime")
    builder.add_edge("crypto_regime", "mtf_analysis")
    builder.add_edge("mtf_analysis", "analyst_swarm")
    builder.add_edge("analyst_swarm", "strategy_select")
    builder.add_edge("strategy_select", "debate_chamber")
    builder.add_edge("debate_chamber", "trader_agent")
    # Gap 7D: multi-asset gate between L4 and L5
    builder.add_edge("trader_agent", "multi_asset")
    builder.add_edge("multi_asset", "risk_team")
    builder.add_edge("risk_team", "drl_engine")
    builder.add_edge("drl_engine", "final_decision")
    builder.add_edge("final_decision", END)

    return builder.compile()


# ─── Singleton compiled graph ─────────────────────────────────────────────────

_compiled_graph = None


def get_apex_graph():
    """Return the compiled APEX graph (singleton, built on first call)."""
    global _compiled_graph
    if _compiled_graph is None:
        logger.info("Building APEX LangGraph...")
        _compiled_graph = build_apex_graph()
        logger.info("APEX LangGraph ready")
    return _compiled_graph
