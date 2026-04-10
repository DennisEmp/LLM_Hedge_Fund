from sqlalchemy import Column, Integer, String, DateTime, Text, Boolean, JSON, ForeignKey, Float
from sqlalchemy.sql import func
from .connection import Base


class HedgeFundFlow(Base):
    """Table to store React Flow configurations (nodes, edges, viewport)"""
    __tablename__ = "hedge_fund_flows"
    
    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Flow metadata
    name = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)
    
    # React Flow state
    nodes = Column(JSON, nullable=False)  # Store React Flow nodes as JSON
    edges = Column(JSON, nullable=False)  # Store React Flow edges as JSON
    viewport = Column(JSON, nullable=True)  # Store viewport state (zoom, x, y)
    data = Column(JSON, nullable=True)  # Store node internal states (tickers, models, etc.)
    
    # Additional metadata
    is_template = Column(Boolean, default=False)  # Mark as template for reuse
    tags = Column(JSON, nullable=True)  # Store tags for categorization


class HedgeFundFlowRun(Base):
    """Table to track individual execution runs of a hedge fund flow"""
    __tablename__ = "hedge_fund_flow_runs"
    
    id = Column(Integer, primary_key=True, index=True)
    flow_id = Column(Integer, ForeignKey("hedge_fund_flows.id"), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Run execution tracking
    status = Column(String(50), nullable=False, default="IDLE")  # IDLE, IN_PROGRESS, COMPLETE, ERROR
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    
    # Run configuration
    trading_mode = Column(String(50), nullable=False, default="one-time")  # one-time, continuous, advisory
    schedule = Column(String(50), nullable=True)  # hourly, daily, weekly (for continuous mode)
    duration = Column(String(50), nullable=True)  # 1day, 1week, 1month (for continuous mode)
    
    # Run data
    request_data = Column(JSON, nullable=True)  # Store the request parameters (tickers, agents, models, etc.)
    initial_portfolio = Column(JSON, nullable=True)  # Store initial portfolio state
    final_portfolio = Column(JSON, nullable=True)  # Store final portfolio state
    results = Column(JSON, nullable=True)  # Store the output/results from the run
    error_message = Column(Text, nullable=True)  # Store error details if run failed
    
    # Metadata
    run_number = Column(Integer, nullable=False, default=1)  # Sequential run number for this flow


class HedgeFundFlowRunCycle(Base):
    """Individual analysis cycles within a trading session"""
    __tablename__ = "hedge_fund_flow_run_cycles"
    
    id = Column(Integer, primary_key=True, index=True)
    flow_run_id = Column(Integer, ForeignKey("hedge_fund_flow_runs.id"), nullable=False, index=True)
    cycle_number = Column(Integer, nullable=False)  # 1, 2, 3, etc. within the run
    
    # Timing
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    started_at = Column(DateTime(timezone=True), nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    
    # Analysis results
    analyst_signals = Column(JSON, nullable=True)  # All agent decisions/signals
    trading_decisions = Column(JSON, nullable=True)  # Portfolio manager decisions
    executed_trades = Column(JSON, nullable=True)  # Actual trades executed (paper trading)
    
    # Portfolio state after this cycle
    portfolio_snapshot = Column(JSON, nullable=True)  # Cash, positions, performance metrics
    
    # Performance metrics for this cycle
    performance_metrics = Column(JSON, nullable=True)  # Returns, sharpe ratio, etc.
    
    # Execution tracking
    status = Column(String(50), nullable=False, default="IN_PROGRESS")  # IN_PROGRESS, COMPLETED, ERROR
    error_message = Column(Text, nullable=True)  # Store error details if cycle failed
    
    # Cost tracking
    llm_calls_count = Column(Integer, nullable=True, default=0)  # Number of LLM calls made
    api_calls_count = Column(Integer, nullable=True, default=0)  # Number of financial API calls made
    estimated_cost = Column(String(20), nullable=True)  # Estimated cost in USD
    
    # Metadata
    trigger_reason = Column(String(100), nullable=True)  # scheduled, manual, market_event, etc.
    market_conditions = Column(JSON, nullable=True)  # Market data snapshot at cycle start


# ─── Learning / Intelligence tables ─────────────────────────────────────────

class ClosedTrade(Base):
    """A fully closed position (buy→sell or short→cover) with realized P&L."""
    __tablename__ = "closed_trades"

    id = Column(Integer, primary_key=True, index=True)
    flow_run_id = Column(Integer, ForeignKey("hedge_fund_flow_runs.id"), nullable=True, index=True)

    # Position identifiers
    ticker = Column(String(20), nullable=False, index=True)
    direction = Column(String(10), nullable=False)  # "long" | "short"

    # Entry / exit
    entry_date = Column(DateTime(timezone=True), nullable=False)
    exit_date = Column(DateTime(timezone=True), nullable=False)
    closed_at = Column(DateTime(timezone=True), server_default=func.now())
    entry_price = Column(Float, nullable=False)
    exit_price = Column(Float, nullable=False)
    quantity = Column(Integer, nullable=False)

    # P&L
    realized_pnl = Column(Float, nullable=False)
    realized_pnl_pct = Column(Float, nullable=False)   # e.g. 0.043 = +4.3%

    # Context at trade entry
    regime_at_entry = Column(String(20), nullable=True)          # bull/bear/high_volatility
    analyst_signals_at_entry = Column(JSON, nullable=True)       # snapshot of all agent signals


class BayesianWinRate(Base):
    """Per-ticker Bayesian win rate (Beta distribution parameters)."""
    __tablename__ = "bayesian_win_rates"

    id = Column(Integer, primary_key=True, index=True)
    ticker = Column(String(20), nullable=False, unique=True, index=True)
    alpha = Column(Float, nullable=False, default=2.0)   # successes + prior
    beta = Column(Float, nullable=False, default=2.0)    # failures  + prior
    trade_count = Column(Integer, nullable=False, default=0)
    last_updated = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class MarketRegime(Base):
    """Latest detected HMM regime per ticker."""
    __tablename__ = "market_regimes"

    id = Column(Integer, primary_key=True, index=True)
    ticker = Column(String(20), nullable=False, unique=True, index=True)
    regime = Column(String(20), nullable=False)              # bull | bear | high_volatility
    confidence = Column(Float, nullable=False, default=0.0)  # posterior probability of current state
    consecutive_sessions = Column(Integer, nullable=False, default=1)
    last_updated = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    regime_params = Column(JSON, nullable=True)   # cached HMM means/covars for fast re-use


class LongTermMemory(Base):
    """Validated lessons promoted from learning loop into long-term memory."""
    __tablename__ = "long_term_memory"

    id = Column(Integer, primary_key=True, index=True)
    domain = Column(String(50), nullable=False, index=True)  # value|growth|macro|technical|sentiment|global
    ticker = Column(String(20), nullable=True, index=True)   # NULL = applies to all tickers
    regime = Column(String(20), nullable=True)               # NULL = regime-agnostic
    signal_context = Column(Text, nullable=False)            # conditions under which the rule applies
    rule_text = Column(Text, nullable=False)                 # the actionable rule
    confidence_score = Column(Float, nullable=False, default=0.5)
    confirmation_count = Column(Integer, nullable=False, default=1)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    last_confirmed_at = Column(DateTime(timezone=True), nullable=True)
    is_active = Column(Boolean, default=True)


class LearningReflection(Base):
    """LLM-generated reflection and extracted rules after a trade closes."""
    __tablename__ = "learning_reflections"

    id = Column(Integer, primary_key=True, index=True)
    closed_trade_id = Column(Integer, ForeignKey("closed_trades.id"), nullable=False, index=True)
    reflection_text = Column(Text, nullable=False)
    extracted_rules = Column(JSON, nullable=True)   # list of {ticker, regime, signal_context, rule_text, confidence}
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class AgentSignalAccuracy(Base):
    """Per-agent, per-trade accuracy record for the learning system."""
    __tablename__ = "agent_signal_accuracy"

    id = Column(Integer, primary_key=True, index=True)
    closed_trade_id = Column(Integer, ForeignKey("closed_trades.id"), nullable=False, index=True)
    agent_id = Column(String(100), nullable=False, index=True)
    ticker = Column(String(20), nullable=False)
    signal_direction = Column(String(20), nullable=False)   # bullish|bearish|neutral
    was_correct = Column(Boolean, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class WalkForwardResult(Base):
    """Results of a walk-forward permutation test run."""
    __tablename__ = "walkforward_results"

    id = Column(Integer, primary_key=True, index=True)
    flow_run_id = Column(Integer, ForeignKey("hedge_fund_flow_runs.id"), nullable=True, index=True)
    strategy_sharpe = Column(Float, nullable=False)
    benchmark_sharpe_mean = Column(Float, nullable=False)
    benchmark_sharpe_std = Column(Float, nullable=False)
    p_value = Column(Float, nullable=False)
    n_permutations = Column(Integer, nullable=False, default=1000)
    is_significant = Column(Boolean, nullable=False)         # p_value < 0.05
    tickers = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


# ─── APEX Intraday tables ─────────────────────────────────────────────────────

class ApexGlobalRegime(Base):
    """
    Latest global market regime snapshot (VIX + SPX-based).
    Written by the APScheduler hourly background job; read by the APEX graph
    at Layer 0 instead of re-computing on every run.
    """
    __tablename__ = "apex_global_regimes"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Regime classification
    trend = Column(String(20), nullable=False)              # Bull | Bear | Chop | Transition
    volatility_regime = Column(String(20), nullable=False)  # Low | Medium | High | Crisis

    # VIX
    vix = Column(Float, nullable=True)
    vix_percentile = Column(Float, nullable=True)           # 0-1, position in 52-week range
    vix_direction = Column(String(10), nullable=True)       # rising | falling | stable

    # SPX / SPY technicals
    trend_strength = Column(Float, nullable=True)           # ADX(14)
    spx_price = Column(Float, nullable=True)
    sma_20 = Column(Float, nullable=True)
    sma_50 = Column(Float, nullable=True)

    # Full metadata snapshot (raw values used for classification)
    regime_metadata = Column(JSON, nullable=True)


class ApexSignal(Base):
    """
    Full record of one APEX decision cycle for a ticker.
    Stores all layer outputs for audit, debugging, and Layer 7 learning.
    """
    __tablename__ = "apex_signals"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    ticker = Column(String(20), nullable=False, index=True)
    timeframe = Column(String(10), nullable=False, default="15min")
    global_regime_id = Column(Integer, ForeignKey("apex_global_regimes.id"), nullable=True)

    # Per-layer outputs (stored as JSON)
    swarm_reports = Column(JSON, nullable=True)
    swarm_consensus = Column(JSON, nullable=True)
    active_strategy = Column(String(50), nullable=True)
    strategy_params = Column(JSON, nullable=True)
    debate_verdict = Column(JSON, nullable=True)
    trade_proposal = Column(JSON, nullable=True)
    risk_assessment = Column(JSON, nullable=True)
    drl_signal = Column(JSON, nullable=True)
    final_decision = Column(JSON, nullable=True)

    # Execution metadata
    latency_ms = Column(Integer, nullable=True)          # total graph execution time
    was_blocked = Column(Boolean, default=False)
    block_reason = Column(String(200), nullable=True)


class ApexTrade(Base):
    """
    Paper trade executed (or skipped) by APEX.
    Designed for eventual Alpaca integration with minimal schema changes.
    """
    __tablename__ = "apex_trades"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    signal_id = Column(Integer, ForeignKey("apex_signals.id"), nullable=True, index=True)

    ticker = Column(String(20), nullable=False, index=True)
    direction = Column(String(10), nullable=False)          # long | short
    strategy = Column(String(50), nullable=True)
    regime_at_entry = Column(String(50), nullable=True)

    # Trade lifecycle
    status = Column(String(20), nullable=False, default="open")  # open | closed | stopped | skipped
    entry_date = Column(DateTime(timezone=True), nullable=True)
    exit_date = Column(DateTime(timezone=True), nullable=True)

    # Prices
    entry_price = Column(Float, nullable=True)
    exit_price = Column(Float, nullable=True)
    stop_price = Column(Float, nullable=True)
    target1_price = Column(Float, nullable=True)
    target2_price = Column(Float, nullable=True)

    # Sizing
    quantity = Column(Integer, nullable=True)
    kelly_size = Column(Float, nullable=True)               # fraction of portfolio

    # P&L (filled on close)
    realized_pnl = Column(Float, nullable=True)
    realized_pnl_pct = Column(Float, nullable=True)

    # Execution flags
    paper_trade = Column(Boolean, default=True)             # always True until Alpaca integration
    exit_reason = Column(String(50), nullable=True)         # hit_target1 | hit_stop | manual | timeout


class DrlExperience(Base):
    """
    PPO experience replay buffer stored in the DB.
    Each row = one state-action-reward-nextstate transition.
    Used by the DRL engine for periodic policy updates.
    """
    __tablename__ = "drl_experiences"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    ticker = Column(String(20), nullable=False, index=True)
    regime = Column(String(20), nullable=True)              # PPO has a separate policy per regime

    # SARS tuple
    state_vector = Column(JSON, nullable=False)             # list[float] — feature vector
    action = Column(Integer, nullable=False)                # 0=skip, 1=long, 2=short
    reward = Column(Float, nullable=False)
    next_state_vector = Column(JSON, nullable=True)
    done = Column(Boolean, default=False)

    # Link to the trade that generated this experience
    apex_trade_id = Column(Integer, ForeignKey("apex_trades.id"), nullable=True)


class SwarmAgentWeight(Base):
    """
    Dynamic per-agent weights updated by the Reflective Agent (Layer 7).
    Weight reflects historical accuracy, regime-specific performance.
    """
    __tablename__ = "swarm_agent_weights"

    id = Column(Integer, primary_key=True, index=True)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    agent_name = Column(String(50), nullable=False, index=True)
    regime = Column(String(20), nullable=True, index=True)  # NULL = regime-agnostic baseline

    weight = Column(Float, nullable=False, default=1.0)
    accuracy = Column(Float, nullable=False, default=0.5)   # rolling accuracy (0-1)
    sample_count = Column(Integer, nullable=False, default=0)
    last_correct = Column(Integer, nullable=False, default=0)   # recent correct signals
    last_total = Column(Integer, nullable=False, default=0)     # recent total signals


# ─── Gap 1: Execution Layer tables ───────────────────────────────────────────

class FillRecord(Base):
    """Per-order execution fill with quality scoring."""
    __tablename__ = "fill_records"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    ticker = Column(String(20), nullable=False, index=True)
    strategy = Column(String(50), nullable=True)
    direction = Column(String(10), nullable=False)        # long | short
    quantity = Column(Integer, nullable=False)
    order_price = Column(Float, nullable=False)
    fill_price = Column(Float, nullable=False)
    vwap_benchmark = Column(Float, nullable=True)
    quality_score_bps = Column(Float, nullable=True)      # execution quality vs VWAP
    execution_efficiency_7d = Column(Float, nullable=True)
    slippage_bps = Column(Float, nullable=True)
    commission_cost = Column(Float, nullable=True)
    total_cost = Column(Float, nullable=True)
    execution_mode = Column(String(20), nullable=True)    # market | vwap | twap


# ─── Gap 2: Meta-Governance tables ───────────────────────────────────────────

class AgentPerformanceRecord(Base):
    """Rolling per-agent metrics for kill-switch governance."""
    __tablename__ = "agent_performance_records"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    agent_name = Column(String(100), nullable=False, index=True)
    signal_accuracy = Column(Float, nullable=True)
    rolling_sharpe_7d = Column(Float, nullable=True)
    rolling_sharpe_30d = Column(Float, nullable=True)
    ic = Column(Float, nullable=True)            # Information Coefficient
    hit_rate = Column(Float, nullable=True)
    trade_count = Column(Integer, nullable=True)


class GovernanceEvent(Base):
    """Kill-switch and circuit-breaker actions log."""
    __tablename__ = "governance_events"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    agent_name = Column(String(100), nullable=False, index=True)  # "SYSTEM" for circuit breaker
    action = Column(String(50), nullable=False)    # weight_killed | weight_reduced | weight_restored | circuit_breaker_*
    reason = Column(Text, nullable=True)
    old_weight = Column(Float, nullable=True)
    new_weight = Column(Float, nullable=True)


# ─── Gap 3: Overfitting & Calibration tables ─────────────────────────────────

class CalibrationRecord(Base):
    """Platt Scaling training samples and fitted coefficients per agent."""
    __tablename__ = "calibration_records"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    agent_name = Column(String(100), nullable=False, index=True)
    stated_confidence = Column(Float, nullable=False)
    outcome = Column(Float, nullable=False)          # 1.0 = correct, 0.0 = incorrect; -1.0 = sentinel
    # Platt coefficients (only populated in coefficient rows)
    platt_a = Column(Float, nullable=True)
    platt_b = Column(Float, nullable=True)
    ece = Column(Float, nullable=True)               # Expected Calibration Error
    sample_count = Column(Integer, nullable=True)
    is_coefficient_row = Column(Boolean, default=False)


class RegimeValidationRecord(Base):
    """Walk-Forward Regime Stratification validation results."""
    __tablename__ = "regime_validation_records"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    backtest_name = Column(String(200), nullable=True)
    is_sharpe = Column(Float, nullable=True)
    oos_sharpe = Column(Float, nullable=True)
    overfit_ratio = Column(Float, nullable=True)
    overfit_warning = Column(Text, nullable=True)
    regime_coverage = Column(JSON, nullable=True)
    fold_results = Column(JSON, nullable=True)
    passed = Column(Boolean, nullable=False, default=True)


class ApiKey(Base):
    """Table to store API keys for various services"""
    __tablename__ = "api_keys"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # API key details
    provider = Column(String(100), nullable=False, unique=True, index=True)  # e.g., "ANTHROPIC_API_KEY"
    key_value = Column(Text, nullable=False)  # The actual API key (encrypted in production)
    is_active = Column(Boolean, default=True)  # Enable/disable without deletion

    # Optional metadata
    description = Column(Text, nullable=True)  # Human-readable description
    last_used = Column(DateTime(timezone=True), nullable=True)  # Track usage


# ─── Gap 7: Futures, Crypto, Hedge tables ────────────────────────────────────

class FuturesContextRecord(Base):
    """Snapshot of futures market context computed by Gap 7B node."""
    __tablename__ = "futures_context_records"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # ES (S&P 500 futures)
    es_price = Column(Float, nullable=True)
    es_trend_4h = Column(String(20), nullable=True)     # uptrend | downtrend | ranging
    globex_overnight_move = Column(Float, nullable=True)  # % overnight ES move
    futures_premium = Column(Float, nullable=True)      # contango/backwardation

    # NQ / CL / GC
    nq_price = Column(Float, nullable=True)
    nq_bias = Column(String(20), nullable=True)
    cl_price = Column(Float, nullable=True)
    cl_trend = Column(String(20), nullable=True)
    gc_price = Column(Float, nullable=True)
    gc_trend = Column(String(20), nullable=True)

    # Composite
    risk_on = Column(Boolean, nullable=True)
    overnight_bias = Column(String(20), nullable=True)  # bullish | bearish | neutral
    macro_notes = Column(JSON, nullable=True)


class CryptoRegimeRecord(Base):
    """Crypto market regime snapshot from Gap 7C (CCXT)."""
    __tablename__ = "crypto_regime_records"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    market_regime = Column(String(30), nullable=True)   # risk_on | risk_off | altseason | neutral
    btc_dominance = Column(Float, nullable=True)
    btc_signal = Column(String(20), nullable=True)
    eth_signal = Column(String(20), nullable=True)
    funding_rate_btc = Column(Float, nullable=True)
    funding_rate_eth = Column(Float, nullable=True)
    regime_reasoning = Column(Text, nullable=True)
    raw_signals = Column(JSON, nullable=True)           # full per-ticker signal dict


class HedgeSuggestionRecord(Base):
    """Beta-hedge suggestion from HedgeCalculator (Gap 7B companion)."""
    __tablename__ = "hedge_suggestion_records"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    instrument = Column(String(20), nullable=False)     # "ES"
    action = Column(String(10), nullable=False)         # "short"
    contracts_needed = Column(Float, nullable=False)
    beta_excess = Column(Float, nullable=False)
    estimated_notional = Column(Float, nullable=False)
    reason = Column(Text, nullable=True)


 