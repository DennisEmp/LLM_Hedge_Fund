"""
Layer 4 — Trader Agent

Aggregates all upstream outputs and produces the definitive trade proposal.

Responsibilities:
  1. Gate check: debate verdict must NOT be "uncertain"
  2. Swarm agreement check: ≥3 agents (out of 6) must agree with debate verdict direction
  3. Refine entry/stop/target from strategy_params using ATR from technical agent
  4. Apply fractional Kelly position sizing (cap: 2% of portfolio per trade)
  5. Finalize trade_proposal with all execution parameters

Position sizing (Kelly, capped at 2%):
  - Win rate from APEX trade history (SwarmAgentWeight proxy or default 0.5)
  - Win/loss ratio from risk/reward of the setup (target1/stop distance)
  - Fractional Kelly: f* × 0.4 (conservative fraction, capped at 0.02 = 2%)

No LLM calls — pure computation.

Output (trade_proposal):
  {
    "proceed":      bool
    "block_reason": str | None
    "direction":    "long" | "short" | "none"
    "entry":        float
    "stop":         float
    "target1":      float
    "target2":      float | None
    "kelly_size":   float   (fraction of portfolio, max 0.02)
    "atr":          float
    "risk_per_share": float
    "reward_per_share": float
    "risk_reward_ratio": float
    "swarm_agreement_count": int
    "rationale":    str
  }
"""
from __future__ import annotations

import logging
from typing import Optional

from src.apex.execution.broker_interface import AbstractBroker, PaperBroker, Order
from src.apex.execution.executor import PaperExecutor, ExecutionMode

logger = logging.getLogger(__name__)

_PAPER_EXECUTOR = PaperExecutor()      # legacy — kept for direct executor path
_DEFAULT_BROKER = PaperBroker()        # C4: default paper broker instance

_MIN_SWARM_AGREEMENT = 3      # minimum agents agreeing with verdict direction
_MAX_KELLY_FRACTION = 0.02    # hard cap: 2% of portfolio per trade
_KELLY_MULTIPLIER = 0.4       # conservative fractional Kelly
_DEFAULT_WIN_RATE = 0.50      # used when no trade history available
_MIN_RISK_REWARD = 1.5        # minimum R:R to proceed


def _count_swarm_agreement(swarm_reports: dict, direction: str) -> int:
    """Count how many swarm agents agree with the given trade direction."""
    target_signal = "bullish" if direction == "long" else "bearish"
    count = 0
    for agent, report in swarm_reports.items():
        if isinstance(report, dict) and report.get("signal") == target_signal:
            count += 1
    return count


def _kelly_size(win_rate: float, risk_per_share: float, reward_per_share: float) -> float:
    """
    Compute fractional Kelly position size as fraction of portfolio.

    Full Kelly: f* = (p × b - q) / b
      p = win rate, q = 1 - p, b = reward/risk ratio
    Fractional Kelly: f* × KELLY_MULTIPLIER, capped at MAX_KELLY_FRACTION.
    """
    if risk_per_share <= 0 or reward_per_share <= 0:
        return 0.01  # fallback 1%

    b = reward_per_share / risk_per_share   # reward/risk ratio
    q = 1.0 - win_rate
    full_kelly = (win_rate * b - q) / b

    if full_kelly <= 0:
        return 0.005  # Kelly is negative → minimal position

    fractional = full_kelly * _KELLY_MULTIPLIER
    return round(min(fractional, _MAX_KELLY_FRACTION), 4)


def _load_win_rate(db, ticker: str, strategy: str) -> float:
    """
    Load historical win rate for this ticker/strategy from APEX trades.
    Falls back to default if insufficient data.
    """
    if db is None:
        return _DEFAULT_WIN_RATE
    try:
        from app.backend.database.models import ApexTrade
        trades = db.query(ApexTrade).filter(
            ApexTrade.ticker == ticker,
            ApexTrade.status == "closed",
            ApexTrade.strategy == strategy,
        ).all()
        if len(trades) < 5:
            return _DEFAULT_WIN_RATE
        wins = sum(1 for t in trades if (t.realized_pnl or 0) > 0)
        return round(wins / len(trades), 3)
    except Exception:
        return _DEFAULT_WIN_RATE


# ─── LangGraph node ───────────────────────────────────────────────────────────

def run_trader_agent_node(state: dict) -> dict:
    """
    Layer 4 LangGraph node — synchronous, no LLM.
    """
    verdict = state.get("debate_verdict", {})
    verdict_signal = verdict.get("verdict", "uncertain")
    verdict_conf = verdict.get("confidence", 0)
    strategy = state.get("active_strategy", "no_setup")
    params = state.get("strategy_params", {})
    swarm = state.get("swarm_reports", {})
    ticker = state.get("ticker", "")
    db = state.get("_db")

    # ── Gate 1: debate verdict ────────────────────────────────────────────────
    if verdict_signal == "uncertain":
        return {"trade_proposal": {
            "proceed": False,
            "block_reason": f"Debate verdict: uncertain (conf={verdict_conf})",
            "direction": "none",
        }}

    # Map verdict to trade direction
    direction = "long" if verdict_signal == "bullish" else "short"

    # Override with strategy direction if specified (e.g. VWAP short)
    strategy_direction = params.get("direction", "none")
    if strategy_direction in ("long", "short"):
        # Debate direction must align with strategy direction
        if strategy_direction != direction:
            return {"trade_proposal": {
                "proceed": False,
                "block_reason": (
                    f"Direction conflict: debate={verdict_signal}, "
                    f"strategy={strategy_direction} — alignment required"
                ),
                "direction": "none",
            }}

    # ── Gate 2: swarm agreement ───────────────────────────────────────────────
    agreement = _count_swarm_agreement(swarm, direction)
    if agreement < _MIN_SWARM_AGREEMENT:
        return {"trade_proposal": {
            "proceed": False,
            "block_reason": (
                f"Insufficient swarm agreement: {agreement}/{_MIN_SWARM_AGREEMENT} required "
                f"for {direction} direction"
            ),
            "direction": direction,
            "swarm_agreement_count": agreement,
        }}

    # ── Extract prices ────────────────────────────────────────────────────────
    entry = params.get("entry", 0.0) or 0.0
    stop = params.get("stop", 0.0) or 0.0
    target1 = params.get("target1", 0.0) or 0.0
    target2 = params.get("target2")
    atr = params.get("atr") or state.get("swarm_reports", {}).get("technical", {}).get("data", {}).get("atr_daily", 0.0) or 0.0

    if entry <= 0 or stop <= 0 or target1 <= 0:
        return {"trade_proposal": {
            "proceed": False,
            "block_reason": f"Invalid price levels: entry={entry} stop={stop} target1={target1}",
            "direction": direction,
        }}

    # ── Risk/reward ───────────────────────────────────────────────────────────
    if direction == "long":
        risk_per_share = entry - stop
        reward_per_share = target1 - entry
    else:
        risk_per_share = stop - entry
        reward_per_share = entry - target1

    if risk_per_share <= 0:
        return {"trade_proposal": {
            "proceed": False,
            "block_reason": f"Invalid risk: entry={entry} stop={stop} direction={direction}",
            "direction": direction,
        }}

    rr_ratio = round(reward_per_share / risk_per_share, 3) if risk_per_share > 0 else 0.0

    # ── Gate 3: minimum R:R ───────────────────────────────────────────────────
    if rr_ratio < _MIN_RISK_REWARD:
        return {"trade_proposal": {
            "proceed": False,
            "block_reason": f"Risk/reward {rr_ratio:.2f} below minimum {_MIN_RISK_REWARD}",
            "direction": direction,
            "risk_reward_ratio": rr_ratio,
        }}

    # ── Kelly position sizing ─────────────────────────────────────────────────
    win_rate = _load_win_rate(db, ticker, strategy)
    kelly = _kelly_size(win_rate, risk_per_share, reward_per_share)

    # ── Gap 6A: Market-Implied KL Calibration ─────────────────────────────────
    kl_reasoning = ""
    try:
        from src.utils.market_calibration import MarketImpliedCalibrator
        api_keys = state.get("api_keys") or {}
        api_key = api_keys.get("POLYGON_API_KEY") or ""
        calibrator = MarketImpliedCalibrator()
        kelly, cal_adj = calibrator.calibrate(
            ticker=ticker,
            swarm_signal=verdict_signal,
            swarm_confidence=verdict_conf,
            kelly_size=kelly,
            api_key=api_key,
            db=db,
        )
        kl_reasoning = f" | KL={cal_adj.kl_divergence:.3f}({cal_adj.regime}) adj×{cal_adj.kelly_adjustment:.2f}"
    except Exception as exc:
        logger.debug("KL calibration skipped: %s", exc)

    # ── Gap 6C: Ensemble Disagreement Kelly Adjustment ─────────────────────────
    disagreement = state.get("ensemble_disagreement_score", 0.0) or 0.0
    if disagreement > 0:
        disagree_factor = 1.0 - 0.5 * disagreement
        kelly = round(kelly * disagree_factor, 4)
        kl_reasoning += f" | disagree={disagreement:.2f} kelly×{disagree_factor:.2f}"

    rationale = (
        f"{direction.upper()} via {strategy} | "
        f"R:R={rr_ratio:.2f} | Kelly={kelly*100:.1f}% | "
        f"Swarm agreement={agreement}/7 | "
        f"Debate conf={verdict_conf}"
        f"{kl_reasoning}"
    )

    logger.info("Trader Agent: %s", rationale)

    base_proposal = {
        "proceed": True,
        "block_reason": None,
        "direction": direction,
        "entry": round(entry, 4),
        "stop": round(stop, 4),
        "target1": round(target1, 4),
        "target2": round(target2, 4) if target2 else None,
        "kelly_size": kelly,
        "atr": round(atr, 4),
        "risk_per_share": round(risk_per_share, 4),
        "reward_per_share": round(reward_per_share, 4),
        "risk_reward_ratio": rr_ratio,
        "swarm_agreement_count": agreement,
        "win_rate_used": win_rate,
        "rationale": rationale,
    }

    # ── Apply slippage via PaperExecutor ─────────────────────────────────────
    portfolio_value = state.get("portfolio_value", 100_000.0) or 100_000.0
    execution_mode = state.get("execution_mode", "market")
    executor: PaperExecutor = state.get("_executor", _PAPER_EXECUTOR)

    try:
        final_proposal, fill_report = executor.integrate_with_trade_proposal(
            base_proposal,
            ticker=ticker,
            portfolio_value=float(portfolio_value),
            execution_mode=execution_mode,
        )
        # Re-check R:R after slippage adjustment
        if final_proposal.get("risk_reward_ratio", 0) < _MIN_RISK_REWARD:
            return {"trade_proposal": {
                "proceed": False,
                "block_reason": (
                    f"Post-slippage R:R {final_proposal['risk_reward_ratio']:.2f} "
                    f"below minimum {_MIN_RISK_REWARD}"
                ),
                "direction": direction,
                "risk_reward_ratio": final_proposal.get("risk_reward_ratio"),
            }}
    except Exception as exc:
        logger.warning("PaperExecutor failed (%s) — using pre-slippage proposal", exc)
        final_proposal = base_proposal

    return {"trade_proposal": final_proposal}
