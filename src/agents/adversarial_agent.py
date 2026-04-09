"""
Adversarial Agent — multi-agent debate layer.

Position in the graph: LAST analyst node, inserted automatically by graph.py
immediately before the risk manager. It receives the full set of analyst
signals already collected in state["data"]["analyst_signals"] and does three
things:

  1. CHALLENGE: Identifies the strongest consensus signal and argues against it,
     surfacing the weakest points in the reasoning.

  2. VERDICT: Returns one of three outcomes per ticker:
       "confirm"  — adversarial analysis failed to find a material flaw;
                    consensus stands.
       "weaken"   — found a significant concern; confidence should be reduced.
       "override" — found a critical flaw; recommends reversing the direction.

  3. MODIFY STATE: Adjusts the analyst_signals of the agents it overrides or
     weakens, so the portfolio manager sees the post-debate signals.

Always uses Claude (claude-sonnet-4-6) regardless of global model config,
because critical reasoning is the primary use case.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Optional

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field
from typing_extensions import Literal

from src.graph.state import AgentState, show_agent_reasoning
from src.utils.progress import progress

logger = logging.getLogger(__name__)

ADVERSARIAL_MODEL = "claude-sonnet-4-6"
ADVERSARIAL_PROVIDER = "Anthropic"


class TickerVerdict(BaseModel):
    verdict: Literal["confirm", "weaken", "override"]
    confidence_adjustment: int = Field(
        description="Points to add (positive) or subtract (negative) from consensus confidence. Range: -50 to +10.",
        ge=-50, le=10,
    )
    new_signal: Optional[Literal["bullish", "bearish", "neutral"]] = Field(
        default=None,
        description="Only set on 'override'. The recommended new signal direction.",
    )
    critique: str = Field(description="Concise critique (max 200 chars) of the consensus position.")


class AdversarialOutput(BaseModel):
    verdicts: dict[str, TickerVerdict] = Field(
        description="Dictionary mapping ticker symbol to adversarial verdict."
    )


def adversarial_agent(state: AgentState, agent_id: str = "adversarial_agent"):
    """
    Challenges the analyst consensus and modifies signals in-place before
    the risk manager runs.
    """
    data = state["data"]
    tickers = data["tickers"]
    analyst_signals = data.get("analyst_signals", {})

    progress.update_status(agent_id, None, "Aggregating analyst consensus")

    # ── Build consensus summary per ticker ────────────────────────────────
    consensus_by_ticker: dict[str, dict] = {}
    for ticker in tickers:
        signals_for_ticker: dict[str, dict] = {}
        for agent_name, agent_data in analyst_signals.items():
            if isinstance(agent_data, dict) and ticker in agent_data:
                signals_for_ticker[agent_name] = agent_data[ticker]
        consensus_by_ticker[ticker] = signals_for_ticker

    if not any(consensus_by_ticker.values()):
        progress.update_status(agent_id, None, "No signals to challenge — skipping")
        return {"messages": state["messages"], "data": data}

    progress.update_status(agent_id, None, "Generating adversarial critique via Claude")

    # ── Call Claude for adversarial analysis ──────────────────────────────
    adversarial_output = _call_adversarial_llm(
        tickers=tickers,
        consensus_by_ticker=consensus_by_ticker,
        state=state,
        agent_id=agent_id,
    )

    if adversarial_output is None:
        progress.update_status(agent_id, None, "Adversarial call failed — using unchanged signals")
        return {"messages": state["messages"], "data": data}

    # ── Apply verdicts to analyst_signals ─────────────────────────────────
    adversarial_analysis: dict[str, dict] = {}
    for ticker, verdict in adversarial_output.verdicts.items():
        if ticker not in tickers:
            continue

        progress.update_status(agent_id, ticker, f"Verdict: {verdict.verdict.upper()} | {verdict.critique[:60]}")

        adversarial_analysis[ticker] = {
            "verdict": verdict.verdict,
            "confidence_adjustment": verdict.confidence_adjustment,
            "new_signal": verdict.new_signal,
            "critique": verdict.critique,
        }

        if verdict.verdict == "confirm":
            # Nothing to change
            continue

        # Apply confidence penalty to all analysts for this ticker
        for agent_name in list(analyst_signals.keys()):
            if not isinstance(analyst_signals[agent_name], dict):
                continue
            if ticker not in analyst_signals[agent_name]:
                continue

            current_conf = analyst_signals[agent_name][ticker].get("confidence", 50)
            new_conf = max(0, min(100, int(current_conf) + verdict.confidence_adjustment))
            analyst_signals[agent_name][ticker]["confidence"] = new_conf

            if verdict.verdict == "override" and verdict.new_signal:
                analyst_signals[agent_name][ticker]["signal"] = verdict.new_signal
                analyst_signals[agent_name][ticker]["adversarial_override"] = True

    # ── Save adversarial signals ───────────────────────────────────────────
    data["analyst_signals"][agent_id] = adversarial_analysis

    # ── Emit message ──────────────────────────────────────────────────────
    message = HumanMessage(content=json.dumps(adversarial_analysis), name=agent_id)

    if state.get("metadata", {}).get("show_reasoning"):
        show_agent_reasoning(adversarial_analysis, "Adversarial Agent")

    progress.update_status(agent_id, None, "Done")

    return {
        "messages": state["messages"] + [message],
        "data": data,
    }


# ─── LLM call ─────────────────────────────────────────────────────────────────

def _call_adversarial_llm(
    tickers: list[str],
    consensus_by_ticker: dict[str, dict],
    state: AgentState,
    agent_id: str,
) -> Optional[AdversarialOutput]:
    """Call Claude for adversarial critique. Always uses Anthropic."""
    from src.utils.llm import call_llm
    from src.utils.api_key import get_api_key_from_state
    from langchain_core.prompts import ChatPromptTemplate

    # Build compact signal summary for the prompt
    signal_summary = _build_signal_summary(tickers, consensus_by_ticker)

    template = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an adversarial trading analyst. Your ONLY job is to challenge "
            "the consensus and find flaws in the bull/bear thesis. You are not trying "
            "to be contrarian for its own sake — you are looking for genuinely "
            "overlooked risks, overconfident signals, or conflicting evidence that the "
            "other analysts ignored.\n\n"
            "For each ticker, output a verdict:\n"
            "  'confirm'  — the consensus is sound, you found no material flaw.\n"
            "  'weaken'   — you found a significant concern; reduce confidence.\n"
            "  'override' — you found a critical flaw; recommend reversing direction.\n\n"
            "Be precise and brief. Do not be contrarian without evidence."
        ),
        (
            "human",
            "Current analyst consensus:\n{signals}\n\n"
            "For each ticker, provide your adversarial verdict.\n"
            "Return JSON only — no commentary outside the JSON structure."
        ),
    ])

    prompt = template.invoke({"signals": signal_summary})

    # Override to always use Claude
    adversarial_state = dict(state)
    adversarial_state["metadata"] = dict(state.get("metadata", {}))
    adversarial_state["metadata"]["model_name"] = ADVERSARIAL_MODEL
    adversarial_state["metadata"]["model_provider"] = ADVERSARIAL_PROVIDER

    try:
        result = call_llm(
            prompt=prompt,
            pydantic_model=AdversarialOutput,
            agent_name=agent_id,
            state=adversarial_state,
        )
        return result
    except Exception as e:
        logger.error("Adversarial LLM call failed: %s", e)
        return None


def _build_signal_summary(tickers: list[str], consensus_by_ticker: dict[str, dict]) -> str:
    """Format analyst signals into a concise prompt-friendly string."""
    lines = []
    for ticker in tickers:
        signals = consensus_by_ticker.get(ticker, {})
        if not signals:
            lines.append(f"\n{ticker}: No signals available.")
            continue
        lines.append(f"\n{ticker}:")
        bull = [(a, d) for a, d in signals.items() if d.get("signal") == "bullish"]
        bear = [(a, d) for a, d in signals.items() if d.get("signal") == "bearish"]
        neut = [(a, d) for a, d in signals.items() if d.get("signal") == "neutral"]

        if bull:
            lines.append(f"  BULLISH ({len(bull)} agents, avg conf {_avg_conf(bull):.0f}%):")
            for a, d in bull[:3]:  # cap at 3 agents to limit tokens
                reasoning = str(d.get("reasoning", ""))[:100]
                lines.append(f"    - {a}: conf={d.get('confidence', '?')} | {reasoning}")
        if bear:
            lines.append(f"  BEARISH ({len(bear)} agents, avg conf {_avg_conf(bear):.0f}%):")
            for a, d in bear[:3]:
                reasoning = str(d.get("reasoning", ""))[:100]
                lines.append(f"    - {a}: conf={d.get('confidence', '?')} | {reasoning}")
        if neut:
            lines.append(f"  NEUTRAL: {len(neut)} agents")

    return "\n".join(lines)


def _avg_conf(agent_signal_pairs: list) -> float:
    confs = [d.get("confidence", 50) for _, d in agent_signal_pairs]
    return sum(confs) / len(confs) if confs else 50.0
