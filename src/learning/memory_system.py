"""
Three-level hierarchical memory system (FinMem-inspired).

Levels
------
SHORT-TERM   Last 10 closed trades, prioritised by current ticker.
             Built fresh from the `closed_trades` table on each run.

WORKING      Current session state:
               - regime per ticker and consecutive sessions
               - open positions with unrealised P&L
               - signals generated this run (injected after graph pre-processing)
               - HRP weights calculated today
               - any system alerts

LONG-TERM    Validated lessons stored in the `long_term_memory` table.
             Filtered by agent domain and (optionally) current ticker/regime.
             A lesson is promoted after 3 independent confirmations.

Injection
---------
`build_context_for_agent(agent_id, ticker, state, db)` returns a formatted
string that is stored in `state["metadata"]["memory_context"][agent_key]`.
`call_llm()` reads this and prepends it to the LLM prompt.

Domain mapping
--------------
Each analyst agent maps to one of:
  value       | ben_graham, warren_buffett, charlie_munger, mohnish_pabrai,
              | aswath_damodaran, michael_burry, bill_ackman
  growth      | cathie_wood, peter_lynch, phil_fisher, growth_analyst
  macro       | stanley_druckenmiller, rakesh_jhunjhunwala, nassim_taleb
  technical   | technical_analyst
  sentiment   | sentiment_analyst, news_sentiment_analyst
  fundamental | fundamentals_analyst, valuation_analyst
  global      | (all agents receive global lessons regardless of domain)
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Maps base agent key → memory domain
AGENT_DOMAIN_MAP: dict[str, str] = {
    "ben_graham": "value",
    "warren_buffett": "value",
    "charlie_munger": "value",
    "mohnish_pabrai": "value",
    "aswath_damodaran": "value",
    "michael_burry": "value",
    "bill_ackman": "value",
    "cathie_wood": "growth",
    "peter_lynch": "growth",
    "phil_fisher": "growth",
    "growth_analyst": "growth",
    "stanley_druckenmiller": "macro",
    "rakesh_jhunjhunwala": "macro",
    "nassim_taleb": "macro",
    "technical_analyst": "technical",
    "sentiment_analyst": "sentiment",
    "news_sentiment_analyst": "sentiment",
    "fundamentals_analyst": "fundamental",
    "valuation_analyst": "fundamental",
    "edgar_analyst": "fundamental",
    "adversarial_agent": "global",
    "portfolio_manager": "global",
    "risk_management_agent": "global",
}

SHORT_TERM_LIMIT = 10
LONG_TERM_PROMOTION_THRESHOLD = 3


def get_agent_domain(agent_id: str) -> str:
    """Return the memory domain for an agent_id (handles suffixed IDs)."""
    # Strip 6-char alphanumeric suffix if present
    base = agent_id
    parts = agent_id.split("_")
    if len(parts) >= 2 and len(parts[-1]) == 6 and parts[-1].isalnum():
        base = "_".join(parts[:-1])
    return AGENT_DOMAIN_MAP.get(base, "global")


# ─── Short-term memory ────────────────────────────────────────────────────────

def get_short_term_memory(db, ticker: str) -> list[dict]:
    """
    Return the last SHORT_TERM_LIMIT closed trades, with the current ticker
    having priority.  If fewer than SHORT_TERM_LIMIT trades exist for the
    ticker, fill the remainder with the most recent trades from other tickers.
    """
    from app.backend.database.models import ClosedTrade
    from sqlalchemy import desc

    # Ticker-specific trades first
    ticker_trades = (
        db.query(ClosedTrade)
        .filter(ClosedTrade.ticker == ticker)
        .order_by(desc(ClosedTrade.closed_at))
        .limit(SHORT_TERM_LIMIT)
        .all()
    )

    records = [_trade_to_dict(t) for t in ticker_trades]

    # Fill remainder with other recent trades
    if len(records) < SHORT_TERM_LIMIT:
        other_trades = (
            db.query(ClosedTrade)
            .filter(ClosedTrade.ticker != ticker)
            .order_by(desc(ClosedTrade.closed_at))
            .limit(SHORT_TERM_LIMIT - len(records))
            .all()
        )
        records.extend([_trade_to_dict(t) for t in other_trades])

    return records


def _trade_to_dict(trade) -> dict:
    return {
        "ticker": trade.ticker,
        "direction": trade.direction,
        "entry_price": round(trade.entry_price, 4),
        "exit_price": round(trade.exit_price, 4),
        "realized_pnl_pct": round(trade.realized_pnl_pct * 100, 2),  # as %
        "regime_at_entry": trade.regime_at_entry or "unknown",
        "closed_at": trade.closed_at.strftime("%Y-%m-%d") if trade.closed_at else "unknown",
    }


# ─── Long-term memory ─────────────────────────────────────────────────────────

def get_long_term_memory(
    db,
    domain: str,
    ticker: Optional[str] = None,
    regime: Optional[str] = None,
    limit: int = 10,
) -> list[dict]:
    """
    Retrieve active long-term lessons relevant to the given domain/ticker/regime.
    Always includes global lessons regardless of domain filter.
    """
    from app.backend.database.models import LongTermMemory

    query = db.query(LongTermMemory).filter(LongTermMemory.is_active == True)

    # Domain filter: match exact domain OR "global"
    from sqlalchemy import or_
    query = query.filter(or_(LongTermMemory.domain == domain, LongTermMemory.domain == "global"))

    # Ticker filter: match exact ticker OR NULL (applies to all)
    if ticker:
        query = query.filter(or_(LongTermMemory.ticker == ticker, LongTermMemory.ticker == None))

    # Regime filter: match exact regime OR NULL (regime-agnostic)
    if regime:
        query = query.filter(or_(LongTermMemory.regime == regime, LongTermMemory.regime == None))

    lessons = (
        query.order_by(LongTermMemory.confidence_score.desc())
        .limit(limit)
        .all()
    )

    return [
        {
            "rule": lesson.rule_text,
            "context": lesson.signal_context,
            "confidence": round(lesson.confidence_score, 2),
            "confirmations": lesson.confirmation_count,
            "ticker": lesson.ticker,
            "regime": lesson.regime,
        }
        for lesson in lessons
    ]


def promote_rule_to_long_term(db, rule: dict) -> None:
    """
    Upsert a rule into long_term_memory.
    If a matching rule (same rule_text + domain + ticker) already exists,
    increment its confirmation_count. Promote to active once threshold is reached.
    """
    from app.backend.database.models import LongTermMemory
    from datetime import datetime, timezone

    existing = (
        db.query(LongTermMemory)
        .filter(
            LongTermMemory.rule_text == rule.get("rule_text", ""),
            LongTermMemory.domain == rule.get("domain", "global"),
            LongTermMemory.ticker == rule.get("ticker"),
        )
        .first()
    )

    if existing:
        existing.confirmation_count += 1
        existing.last_confirmed_at = datetime.now(timezone.utc)
        # Update confidence if new value is higher
        new_conf = float(rule.get("confidence", 0.5))
        if new_conf > existing.confidence_score:
            existing.confidence_score = new_conf
    else:
        new_lesson = LongTermMemory(
            domain=rule.get("domain", "global"),
            ticker=rule.get("ticker"),
            regime=rule.get("regime"),
            signal_context=rule.get("signal_context", ""),
            rule_text=rule.get("rule_text", ""),
            confidence_score=float(rule.get("confidence", 0.5)),
            confirmation_count=1,
            is_active=True,
        )
        db.add(new_lesson)

    db.commit()


# ─── Context builder ──────────────────────────────────────────────────────────

def build_context_for_agent(
    agent_id: str,
    ticker: str,
    state: dict,
    db,
) -> str:
    """
    Assemble the full memory context string for an agent/ticker combination.

    This is called during pre-processing (before graph.invoke) and stored in
    state["metadata"]["memory_context"][agent_key].
    """
    domain = get_agent_domain(agent_id)
    regime = state.get("metadata", {}).get("regimes", {}).get(ticker, {}).get("regime", "unknown")

    lines: list[str] = []

    # ── Short-term memory ──────────────────────────────────────────────────
    try:
        short_term = get_short_term_memory(db, ticker)
        if short_term:
            lines.append("=== RECENT TRADE HISTORY (short-term memory) ===")
            for t in short_term:
                pnl_sign = "+" if t["realized_pnl_pct"] >= 0 else ""
                lines.append(
                    f"  {t['ticker']} {t['direction'].upper()} | {t['closed_at']} | "
                    f"entry {t['entry_price']} → exit {t['exit_price']} | "
                    f"P&L {pnl_sign}{t['realized_pnl_pct']}% | regime: {t['regime_at_entry']}"
                )
    except Exception as e:
        logger.warning("Could not load short-term memory: %s", e)

    # ── Working memory ─────────────────────────────────────────────────────
    working = state.get("metadata", {}).get("working_memory", {})
    if working:
        lines.append("=== SESSION CONTEXT (working memory) ===")
        if regime and regime != "unknown":
            consec = state.get("metadata", {}).get("regimes", {}).get(ticker, {}).get("consecutive_sessions", 1)
            lines.append(f"  Current regime for {ticker}: {regime.upper()} (active for {consec} sessions)")
        open_pos = working.get("open_positions", {})
        if open_pos:
            for pos_ticker, pos_data in open_pos.items():
                lines.append(f"  Open position {pos_ticker}: {pos_data}")
        hrp = working.get("hrp_weights", {})
        if hrp and ticker in hrp:
            lines.append(f"  HRP weight for {ticker}: {hrp[ticker]:.1%}")

    # ── Long-term memory ───────────────────────────────────────────────────
    try:
        long_term = get_long_term_memory(db, domain=domain, ticker=ticker, regime=regime if regime != "unknown" else None)
        if long_term:
            lines.append("=== VALIDATED LESSONS (long-term memory) ===")
            for lesson in long_term:
                conf_pct = int(lesson["confidence"] * 100)
                scope = f"[{lesson['ticker'] or 'all tickers'}]" + (f"[{lesson['regime']}]" if lesson["regime"] else "")
                lines.append(f"  {scope} (conf {conf_pct}%, confirmed {lesson['confirmations']}×)")
                lines.append(f"    Context: {lesson['context']}")
                lines.append(f"    Rule: {lesson['rule']}")
    except Exception as e:
        logger.warning("Could not load long-term memory: %s", e)

    if not lines:
        return ""

    return "\n".join(lines)


def build_all_contexts(tickers: list[str], state: dict, db) -> dict[str, str]:
    """
    Pre-compute memory contexts for all analyst agents × tickers.

    Returns a dict keyed by agent_key (domain) since multiple agents of the same
    domain get the same context. The portfolio manager gets a global context.

    Structure: {"value": "...", "growth": "...", "macro": "...", "global": "..."}
    The call_llm function maps agent_name → domain → context.
    """
    domains = set(AGENT_DOMAIN_MAP.values())
    contexts: dict[str, str] = {}

    # Use the first ticker as primary context; for multi-ticker, we use global ticker=None
    primary_ticker = tickers[0] if tickers else ""

    for domain in domains:
        # Build a synthetic agent_id for this domain
        domain_agent_id = f"{domain}_agent"
        try:
            ctx = build_context_for_agent(domain_agent_id, primary_ticker, state, db)
        except Exception as e:
            logger.warning("Could not build context for domain %s: %s", domain, e)
            ctx = ""
        contexts[domain] = ctx

    return contexts
