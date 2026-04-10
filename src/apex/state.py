"""
ApexState — shared state that flows through all 8 APEX layers.

Design rules:
  - Agents ONLY write to their own output fields; they read all fields above them.
  - All inter-layer data is structured JSON (dict), not free text.
  - Natural language is permitted ONLY inside layer3 (debate_history entries).
  - Fields annotated with merge_dicts are updated by single agents.
  - Fields annotated with operator.add accumulate across agents (e.g. messages, debate rounds).
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, Sequence

from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict


def _merge(a: dict, b: dict) -> dict:
    return {**a, **b}


class ApexState(TypedDict):
    # ── Input ─────────────────────────────────────────────────────────────────
    ticker: str
    timeframe: str          # "15min" (15 minutes minimum, no scalping)
    current_date: str       # YYYY-MM-DD
    current_time: str       # HH:MM ET
    api_keys: dict          # forwarded from request

    # ── Layer 0 — Global Regime ───────────────────────────────────────────────
    # Written by scheduler (background) or fetched from DB at graph start.
    # {
    #   trend:              "Bull" | "Bear" | "Chop" | "Transition"
    #   volatility_regime:  "Low" | "Medium" | "High" | "Crisis"
    #   vix:                float
    #   vix_percentile:     float (0-1, position in 52-week range)
    #   vix_direction:      "rising" | "falling" | "stable"
    #   trend_strength:     float  (ADX 14)
    #   spx_price:          float
    #   sma_20:             float
    #   sma_50:             float
    #   updated_at:         str ISO timestamp
    # }
    global_regime: Annotated[dict, _merge]

    # ── Layer 1 — Analyst Swarm ───────────────────────────────────────────────
    # Each agent key maps to a structured report dict.
    # {
    #   "macro":             { signal, confidence, reasoning, data }
    #   "catalyst":          { signal, confidence, reasoning, data }
    #   "sentiment":         { signal, confidence, reasoning, data }
    #   "technical":         { signal, confidence, reasoning, data }
    #   "options_flow":      { signal, confidence, reasoning, data }
    #   "microstructure":    { signal, confidence, reasoning, data, key_levels }
    #   "social_sentiment":  { signal, confidence, reasoning, data }
    # }
    # signal values: "bullish" | "bearish" | "neutral"
    # confidence:    int 0-100
    swarm_reports: Annotated[dict, _merge]

    # Microstructure key levels from Layer 1 (Gap 5D/5E) — consumed by Layer 2.
    # {
    #   poc, vah, val, vah_val_position, book_imbalance, cumulative_delta,
    #   spread_bps, nearest_imbalance_zone, imbalance_zone_side, ...
    # }
    microstructure_levels: Annotated[dict, _merge]

    # Weighted swarm consensus (computed after all swarm agents complete)
    # { signal, confidence, bullish_count, bearish_count, neutral_count,
    #   agent_weights_used }
    swarm_consensus: Annotated[dict, _merge]

    # Gap 6C: Ensemble disagreement score [0, 1].
    # 0 = perfect consensus, 1 = perfectly split.
    # Used by L3 (debate skip/DA) and L4 (Kelly reduction).
    ensemble_disagreement_score: float

    # Gap 7A: Multi-timeframe analysis (computed before L2, used as hard filter)
    # { daily_bias: "bullish"|"bearish"|"neutral",
    #   h4_trend: "uptrend"|"downtrend"|"ranging",
    #   weekly_momentum: float (slope EMA20 last 5 daily candles),
    #   mtf_aligned: bool (daily_bias + h4_trend + APEX swarm all agree) }
    mtf_analysis: Annotated[dict, _merge]

    # Gap 7B: Futures context (ES, NQ, CL, GC) — enriches L0 regime
    # { es_trend_4h: str, globex_overnight_move: float,
    #   futures_premium: float, nq_bias: str, cl_trend: str }
    futures_context: Annotated[dict, _merge]

    # Gap 7C: Crypto regime context (CCXT/Binance — 24/7)
    # { market_regime: "risk_on"|"risk_off"|"altseason"|"neutral",
    #   btc_dominance: float, btc_signal: str, eth_signal: str,
    #   funding_rate_btc: float, funding_rate_eth: float,
    #   regime_reasoning: str, signals: dict }
    crypto_signals: Annotated[dict, _merge]

    # Gap 7D: Multi-asset portfolio context (equity/crypto/cash/hedge)
    # { portfolio_heat: float, heat_blocked: bool,
    #   equity_weight: float, crypto_weight: float, futures_weight: float,
    #   btc_spy_correlation: float, correlation_stress: bool,
    #   exposure_scalar: float, hrp_weights: dict, budget_violations: list }
    multi_asset_context: Annotated[dict, _merge]

    # ── Layer 2 — Strategy Selector ───────────────────────────────────────────
    # Name of the selected strategy module or "none" if Tudor filter blocks
    active_strategy: str

    # Structured output from the selected strategy module:
    # { entry, stop, target1, target2, strategy_confidence,
    #   rationale, setup_quality }
    strategy_params: Annotated[dict, _merge]

    # ── Layer 3 — Debate Chamber ─────────────────────────────────────────────
    # Accumulates round by round: each append is one agent turn.
    # Each entry: { role: "bull"|"bear"|"devil_advocate"|"facilitator",
    #               round: int, content: str }
    debate_history: Annotated[list, operator.add]

    # Final facilitator verdict:
    # { verdict: "bullish"|"bearish"|"uncertain", confidence: int,
    #   reasoning: str, key_bull_points: list, key_bear_points: list }
    debate_verdict: Annotated[dict, _merge]

    # Devil's Advocate transcript (str or None).
    # Set when both Bull+Bear confidence >= threshold; persisted to DB.
    devil_advocate_transcript: Optional[str]

    # ── Layer 4 — Execution metadata (set by PaperExecutor) ──────────────────
    execution_mode: str          # "market" | "vwap" | "twap"
    fill_report: Annotated[dict, _merge]   # FillReport fields after execution

    # ── Layer 4 — Trader Agent ────────────────────────────────────────────────
    # {
    #   entry:       float
    #   stop:        float
    #   target1:     float
    #   target2:     float | None
    #   kelly_size:  float   (fraction of portfolio, capped at 2%)
    #   atr:         float
    #   direction:   "long" | "short"
    #   rationale:   str
    #   swarm_agreement_count: int  (≥3 required to proceed)
    # }
    trade_proposal: Annotated[dict, _merge]

    # ── Layer 5 — Risk Management Team ───────────────────────────────────────
    # {
    #   risk_seeking:     { proceed, reasoning, adjusted_size }
    #   risk_neutral:     { proceed, reasoning, adjusted_size }
    #   risk_conservative:{ proceed, reasoning, adjusted_size }
    #   fund_manager:     { proceed, final_size, reasoning, dominant_view }
    #   correlation_check:{ max_correlation, correlated_tickers, passed }
    # }
    risk_assessment: Annotated[dict, _merge]

    # ── Layer 6 — DRL Engine ─────────────────────────────────────────────────
    # {
    #   action:      "proceed" | "skip"
    #   confidence:  float (0-1)
    #   q_value:     float
    #   regime_policy: str  (which policy was used)
    #   training_steps: int
    # }
    drl_signal: Annotated[dict, _merge]

    # ── Layer 7 — Reflective Agent (pre-trade context) ────────────────────────
    # Retrieved from ChromaDB before the graph runs
    similar_trades: list        # list of { id, similarity, trade_summary, outcome }
    memory_context: str         # formatted string injected into agent prompts

    # ── Final output ─────────────────────────────────────────────────────────
    # {
    #   decision:      "execute" | "skip" | "blocked"
    #   block_reason:  str | None
    #   ticker:        str
    #   direction:     "long" | "short"
    #   entry:         float
    #   stop:          float
    #   target1:       float
    #   target2:       float | None
    #   position_size: float  (final size after all risk adjustments)
    #   strategy:      str
    #   regime:        str
    #   confidence:    int
    # }
    final_decision: Annotated[dict, _merge]

    # ── Shared infrastructure ─────────────────────────────────────────────────
    messages: Annotated[Sequence[BaseMessage], operator.add]
    metadata: Annotated[dict, _merge]   # for debugging / logging
