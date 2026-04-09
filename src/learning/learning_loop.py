"""
Async post-trade learning loop.

Triggered in background after every closed trade. Steps:
  1. Record per-agent signal accuracy (agent_signal_accuracy table).
  2. Call Claude (always Anthropic) with a structured reflection prompt.
  3. Parse extracted rules from the response (structured JSON).
  4. Persist reflection + rules to learning_reflections table.
  5. For each extracted rule: call promote_rule_to_long_term — auto-promotes
     to long_term_memory once confirmation_count >= PROMOTION_THRESHOLD (3).
  6. Update Bayesian win rate for the ticker.

The loop is fire-and-forget (asyncio.create_task) and must not raise
exceptions that block the main request/response cycle.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

REFLECTION_MODEL = "claude-sonnet-4-6"   # always Claude regardless of global config
REFLECTION_MAX_TOKENS = 2000


async def run_learning_loop(
    closed_trade_id: int,
    db_session_factory,
    api_key: Optional[str] = None,
) -> None:
    """
    Fire-and-forget coroutine. Catches all exceptions internally.

    Args:
        closed_trade_id: PK of the ClosedTrade row just created.
        db_session_factory: Callable that returns a new SQLAlchemy Session.
        api_key: Anthropic API key override (falls back to env var).
    """
    try:
        await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: _run_learning_loop_sync(closed_trade_id, db_session_factory, api_key),
        )
    except Exception as e:
        logger.error("Learning loop failed for trade %d: %s", closed_trade_id, e)


def _run_learning_loop_sync(
    closed_trade_id: int,
    db_session_factory,
    api_key: Optional[str],
) -> None:
    """Synchronous implementation run inside a thread executor."""
    from app.backend.database.models import (
        ClosedTrade, AgentSignalAccuracy, LearningReflection,
    )
    from src.learning.bayesian_tracker import update_win_rate
    from src.learning.memory_system import promote_rule_to_long_term, AGENT_DOMAIN_MAP

    db = db_session_factory()
    try:
        trade = db.query(ClosedTrade).filter(ClosedTrade.id == closed_trade_id).first()
        if not trade:
            logger.warning("Learning loop: trade %d not found", closed_trade_id)
            return

        # ── 1. Update Bayesian win rate ────────────────────────────────────
        won = trade.realized_pnl > 0
        update_win_rate(db, trade.ticker, won)

        # ── 2. Record per-agent accuracy ──────────────────────────────────
        signals = trade.analyst_signals_at_entry or {}
        pnl_direction = "long" if trade.realized_pnl > 0 else "short_or_flat"

        for agent_id, agent_signals in signals.items():
            if isinstance(agent_signals, dict) and trade.ticker in agent_signals:
                ticker_signal = agent_signals[trade.ticker]
                sig_direction = ticker_signal.get("signal", "neutral")
                # Correct if: bullish + positive PnL, or bearish + negative PnL
                was_correct = (
                    (sig_direction == "bullish" and trade.realized_pnl > 0 and trade.direction == "long") or
                    (sig_direction == "bearish" and trade.realized_pnl < 0 and trade.direction == "long") or
                    (sig_direction == "bearish" and trade.realized_pnl > 0 and trade.direction == "short") or
                    (sig_direction == "bullish" and trade.realized_pnl < 0 and trade.direction == "short")
                )
                accuracy_row = AgentSignalAccuracy(
                    closed_trade_id=closed_trade_id,
                    agent_id=agent_id,
                    ticker=trade.ticker,
                    signal_direction=sig_direction,
                    was_correct=was_correct,
                )
                db.add(accuracy_row)

        db.commit()

        # ── 3. Build reflection prompt ─────────────────────────────────────
        prompt = _build_reflection_prompt(trade, signals)

        # ── 4. Call Claude for reflection ──────────────────────────────────
        reflection_text, extracted_rules = _call_claude_reflection(prompt, api_key)

        # ── 5. Persist reflection ──────────────────────────────────────────
        reflection_row = LearningReflection(
            closed_trade_id=closed_trade_id,
            reflection_text=reflection_text,
            extracted_rules=extracted_rules,
        )
        db.add(reflection_row)
        db.commit()

        # ── 6. Promote validated rules to long-term memory ─────────────────
        if extracted_rules:
            for rule in extracted_rules:
                try:
                    # Enrich with domain from agent context if available
                    if "agent_id" in rule:
                        from src.learning.memory_system import get_agent_domain
                        rule["domain"] = get_agent_domain(rule["agent_id"])
                    else:
                        rule.setdefault("domain", "global")
                    promote_rule_to_long_term(db, rule)
                except Exception as e:
                    logger.warning("Could not promote rule: %s — %s", rule, e)

        logger.info("Learning loop completed for trade %d (%s %s, PnL %.2f%%)",
                    closed_trade_id, trade.ticker, trade.direction,
                    trade.realized_pnl_pct * 100)

    except Exception as e:
        logger.error("Learning loop sync error for trade %d: %s", closed_trade_id, e)
    finally:
        db.close()


# ─── Reflection prompt ────────────────────────────────────────────────────────

def _build_reflection_prompt(trade, signals: dict) -> str:
    pnl_pct = round(trade.realized_pnl_pct * 100, 2)
    outcome = "PROFIT" if trade.realized_pnl > 0 else "LOSS"

    # Format agent signals summary
    signal_lines = []
    if signals and trade.ticker in (list(v.keys()) for v in signals.values() if isinstance(v, dict)):
        pass  # handled below
    for agent_id, agent_data in signals.items():
        if isinstance(agent_data, dict):
            ticker_data = agent_data.get(trade.ticker, {})
            if ticker_data:
                sig = ticker_data.get("signal", "N/A")
                conf = ticker_data.get("confidence", "N/A")
                signal_lines.append(f"  {agent_id}: {sig} (confidence: {conf})")

    signals_text = "\n".join(signal_lines) if signal_lines else "  No agent signals recorded."

    return f"""You are a systematic trading analyst performing a post-trade analysis.

TRADE DETAILS:
  Ticker:     {trade.ticker}
  Direction:  {trade.direction.upper()}
  Entry date: {trade.entry_date}
  Exit date:  {trade.exit_date}
  Entry price: {trade.entry_price}
  Exit price:  {trade.exit_price}
  Quantity:   {trade.quantity} shares
  Realized P&L: ${trade.realized_pnl:.2f} ({pnl_pct:+.2f}%)
  Outcome:    {outcome}
  Regime at entry: {trade.regime_at_entry or "unknown"}

ANALYST SIGNALS AT ENTRY:
{signals_text}

TASK:
Analyze this trade and extract concrete, actionable rules for future decisions.

You MUST respond with a JSON object in exactly this format:
{{
  "reflection": "2-3 paragraph analysis of what happened, why, and what to learn",
  "rules": [
    {{
      "ticker": "{trade.ticker} or null if applies broadly",
      "regime": "{trade.regime_at_entry or null if regime-agnostic}",
      "domain": "value|growth|macro|technical|sentiment|fundamental|global",
      "signal_context": "specific conditions under which this rule applies",
      "rule_text": "concrete actionable rule in imperative form",
      "confidence": 0.0 to 1.0
    }}
  ]
}}

Rules should be:
- Concrete and actionable ("When X, do Y"), not vague
- Based on what actually happened in this trade
- Maximum 3 rules per trade
- Only include rules with confidence >= 0.5
"""


def _call_claude_reflection(prompt: str, api_key: Optional[str]) -> tuple[str, list[dict]]:
    """
    Call Claude Anthropic for reflection. Returns (reflection_text, extracted_rules).
    Falls back to empty on any error.
    """
    try:
        from anthropic import Anthropic

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            logger.warning("No Anthropic API key available for learning loop reflection.")
            return "Reflection skipped: no Anthropic API key.", []

        client = Anthropic(api_key=key)
        response = client.messages.create(
            model=REFLECTION_MODEL,
            max_tokens=REFLECTION_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )

        raw = response.content[0].text.strip()

        # Parse JSON response
        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        parsed = json.loads(raw)
        reflection_text = parsed.get("reflection", raw)
        rules = parsed.get("rules", [])

        # Validate rule structure
        valid_rules = []
        for r in rules:
            if all(k in r for k in ("rule_text", "domain", "signal_context")):
                valid_rules.append(r)

        return reflection_text, valid_rules

    except json.JSONDecodeError as e:
        logger.warning("Could not parse Claude reflection JSON: %s", e)
        return raw if "raw" in dir() else "Parse error", []
    except Exception as e:
        logger.error("Claude reflection call failed: %s", e)
        return f"Reflection error: {e}", []


# ─── Trade closing helper ──────────────────────────────────────────────────────

def record_closed_trade(
    db,
    ticker: str,
    direction: str,
    entry_date: datetime,
    exit_date: datetime,
    entry_price: float,
    exit_price: float,
    quantity: int,
    analyst_signals_at_entry: dict,
    regime_at_entry: Optional[str] = None,
    flow_run_id: Optional[int] = None,
) -> int:
    """
    Persist a closed trade to the database.
    Returns the new ClosedTrade.id.
    """
    from app.backend.database.models import ClosedTrade

    if direction == "long":
        realized_pnl = (exit_price - entry_price) * quantity
        realized_pnl_pct = (exit_price - entry_price) / entry_price if entry_price > 0 else 0.0
    else:  # short
        realized_pnl = (entry_price - exit_price) * quantity
        realized_pnl_pct = (entry_price - exit_price) / entry_price if entry_price > 0 else 0.0

    trade = ClosedTrade(
        flow_run_id=flow_run_id,
        ticker=ticker,
        direction=direction,
        entry_date=entry_date,
        exit_date=exit_date,
        entry_price=entry_price,
        exit_price=exit_price,
        quantity=quantity,
        realized_pnl=realized_pnl,
        realized_pnl_pct=realized_pnl_pct,
        regime_at_entry=regime_at_entry,
        analyst_signals_at_entry=analyst_signals_at_entry,
    )
    db.add(trade)
    db.commit()
    db.refresh(trade)
    return trade.id
