"""
Bayesian win-rate tracker per ticker.

Uses a Beta distribution as the conjugate prior for a Bernoulli win/loss model.
On each closed trade, the posterior is updated:
  - Win  → alpha += 1
  - Loss → beta  += 1

Prior Beta(2, 2) is used — slightly informative toward 50%, not completely flat.
The posterior mean is alpha / (alpha + beta), which equals the MAP estimate.

A win-rate estimate is only considered reliable once at least MIN_TRADES have
been recorded (configurable, default 20).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

ALPHA_PRIOR = 2.0
BETA_PRIOR = 2.0
MIN_TRADES_FOR_RELIABILITY = 20


@dataclass
class WinRateEstimate:
    ticker: str
    win_rate: float          # posterior mean = alpha / (alpha + beta)
    alpha: float
    beta: float
    trade_count: int
    is_reliable: bool        # True when trade_count >= MIN_TRADES_FOR_RELIABILITY
    credible_interval_lo: float   # 5th percentile of Beta posterior
    credible_interval_hi: float   # 95th percentile of Beta posterior

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "win_rate": round(self.win_rate, 4),
            "trade_count": self.trade_count,
            "is_reliable": self.is_reliable,
            "credible_interval": [round(self.credible_interval_lo, 4), round(self.credible_interval_hi, 4)],
        }


# ─── DB operations ────────────────────────────────────────────────────────────

def update_win_rate(db, ticker: str, won: bool) -> WinRateEstimate:
    """
    Record a trade outcome and return the updated posterior estimate.

    Args:
        db: SQLAlchemy Session.
        ticker: Ticker symbol.
        won: True if the trade was profitable (realized_pnl > 0).

    Returns:
        Updated WinRateEstimate.
    """
    from app.backend.database.models import BayesianWinRate

    row = db.query(BayesianWinRate).filter(BayesianWinRate.ticker == ticker).first()

    if row is None:
        row = BayesianWinRate(
            ticker=ticker,
            alpha=ALPHA_PRIOR,
            beta=BETA_PRIOR,
            trade_count=0,
        )
        db.add(row)

    if won:
        row.alpha += 1.0
    else:
        row.beta += 1.0
    row.trade_count += 1

    db.commit()
    db.refresh(row)

    return _estimate_from_row(row)


def get_win_rate(db, ticker: str) -> WinRateEstimate:
    """
    Retrieve the current Bayesian win-rate estimate for a ticker.
    Returns a fresh prior estimate if no data exists yet.
    """
    from app.backend.database.models import BayesianWinRate

    row = db.query(BayesianWinRate).filter(BayesianWinRate.ticker == ticker).first()
    if row is None:
        return WinRateEstimate(
            ticker=ticker,
            win_rate=ALPHA_PRIOR / (ALPHA_PRIOR + BETA_PRIOR),
            alpha=ALPHA_PRIOR,
            beta=BETA_PRIOR,
            trade_count=0,
            is_reliable=False,
            credible_interval_lo=_beta_ppf(0.05, ALPHA_PRIOR, BETA_PRIOR),
            credible_interval_hi=_beta_ppf(0.95, ALPHA_PRIOR, BETA_PRIOR),
        )
    return _estimate_from_row(row)


def get_all_win_rates(db) -> dict[str, WinRateEstimate]:
    """Return win-rate estimates for all tracked tickers."""
    from app.backend.database.models import BayesianWinRate

    rows = db.query(BayesianWinRate).all()
    return {row.ticker: _estimate_from_row(row) for row in rows}


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _estimate_from_row(row) -> WinRateEstimate:
    alpha, beta = float(row.alpha), float(row.beta)
    win_rate = alpha / (alpha + beta)
    return WinRateEstimate(
        ticker=row.ticker,
        win_rate=win_rate,
        alpha=alpha,
        beta=beta,
        trade_count=int(row.trade_count),
        is_reliable=row.trade_count >= MIN_TRADES_FOR_RELIABILITY,
        credible_interval_lo=_beta_ppf(0.05, alpha, beta),
        credible_interval_hi=_beta_ppf(0.95, alpha, beta),
    )


def _beta_ppf(p: float, alpha: float, beta: float) -> float:
    """Beta distribution percent-point function (quantile) — closed-form approx via regularised incomplete beta."""
    # Use scipy if available, otherwise use a fast Newton's method approximation
    try:
        from scipy.stats import beta as scipy_beta
        return float(scipy_beta.ppf(p, alpha, beta))
    except ImportError:
        # Fallback: mean ± z * std
        mean = alpha / (alpha + beta)
        var = alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1))
        std = var ** 0.5
        z = 1.645 if p > 0.5 else -1.645
        return float(max(0.0, min(1.0, mean + z * std)))
