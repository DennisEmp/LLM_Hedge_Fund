"""
DB-backed Kelly criterion position sizing.

Combines:
  1. Bayesian win rate (per ticker, from bayesian_win_rates table)
  2. Historical avg win / avg loss (from closed_trades table)
  3. Regime-specific Kelly fraction (from regime_config.json)

If the ticker has fewer than MIN_TRADES_FOR_RELIABILITY closed trades, falls back
to a conservative fixed sizing (FALLBACK_ALLOCATION).

Formula (fractional Kelly):
  b = avg_win_pct / avg_loss_pct
  f* = (p*b - q) / b   [full Kelly]
  f  = f* × kelly_fraction  [fractional]

Returned value is clamped to [0, max_allocation].
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

FALLBACK_ALLOCATION = 0.05          # 5% conservative fallback when insufficient data
MAX_ALLOCATION = 0.20               # hard cap regardless of formula output
DEFAULT_AVG_WIN_PCT = 0.08          # assumed 8% avg win when no history
DEFAULT_AVG_LOSS_PCT = 0.04         # assumed 4% avg loss when no history


@dataclass
class KellyResult:
    ticker: str
    regime: str
    win_rate: float
    avg_win_pct: float
    avg_loss_pct: float
    kelly_full: float
    kelly_fraction_applied: float
    kelly_size: float          # final allocation as fraction of portfolio
    is_reliable: bool
    data_source: str           # "db_history" | "fallback"


def compute_kelly(
    db,
    ticker: str,
    regime: str = "unknown",
) -> KellyResult:
    """
    Compute Kelly position size using live DB history.

    Args:
        db: SQLAlchemy Session.
        ticker: Ticker symbol.
        regime: Current regime ("bull", "bear", "high_volatility", "unknown").

    Returns:
        KellyResult with optimal allocation fraction.
    """
    from src.learning.bayesian_tracker import get_win_rate, MIN_TRADES_FOR_RELIABILITY
    from src.learning.regime_detector import get_regime_params
    from app.backend.database.models import ClosedTrade
    from sqlalchemy import func

    win_estimate = get_win_rate(db, ticker)
    regime_params = get_regime_params(regime)
    kelly_fraction = regime_params.get("kelly_fraction", 0.20)

    # Compute avg_win_pct and avg_loss_pct from closed_trades
    wins = (
        db.query(ClosedTrade)
        .filter(ClosedTrade.ticker == ticker, ClosedTrade.realized_pnl > 0)
        .all()
    )
    losses = (
        db.query(ClosedTrade)
        .filter(ClosedTrade.ticker == ticker, ClosedTrade.realized_pnl <= 0)
        .all()
    )

    if wins:
        avg_win_pct = float(sum(t.realized_pnl_pct for t in wins) / len(wins))
    else:
        avg_win_pct = DEFAULT_AVG_WIN_PCT

    if losses:
        avg_loss_pct = abs(float(sum(t.realized_pnl_pct for t in losses) / len(losses)))
    else:
        avg_loss_pct = DEFAULT_AVG_LOSS_PCT

    # Guard: ensure avg_loss_pct > 0
    avg_loss_pct = max(avg_loss_pct, 0.001)

    is_reliable = win_estimate.is_reliable
    data_source = "db_history" if is_reliable else "fallback"

    if not is_reliable:
        # Conservative fixed sizing before MIN_TRADES threshold
        return KellyResult(
            ticker=ticker,
            regime=regime,
            win_rate=win_estimate.win_rate,
            avg_win_pct=avg_win_pct,
            avg_loss_pct=avg_loss_pct,
            kelly_full=0.0,
            kelly_fraction_applied=kelly_fraction,
            kelly_size=FALLBACK_ALLOCATION,
            is_reliable=False,
            data_source=data_source,
        )

    win_prob = win_estimate.win_rate
    loss_prob = 1.0 - win_prob
    b = avg_win_pct / avg_loss_pct

    kelly_full = (win_prob * b - loss_prob) / b
    kelly_size = float(max(0.0, min(MAX_ALLOCATION, kelly_full * kelly_fraction)))

    return KellyResult(
        ticker=ticker,
        regime=regime,
        win_rate=win_prob,
        avg_win_pct=avg_win_pct,
        avg_loss_pct=avg_loss_pct,
        kelly_full=kelly_full,
        kelly_fraction_applied=kelly_fraction,
        kelly_size=kelly_size,
        is_reliable=True,
        data_source=data_source,
    )


def compute_kelly_batch(
    db,
    tickers: list[str],
    regimes: dict[str, str],
) -> dict[str, KellyResult]:
    """Compute Kelly for multiple tickers. regimes = {ticker: regime_str}."""
    return {
        ticker: compute_kelly(db, ticker, regimes.get(ticker, "unknown"))
        for ticker in tickers
    }
