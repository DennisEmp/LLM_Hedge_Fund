"""
Walk-forward validation with permutation test.

Given a backtest portfolio-value series, determines whether the strategy
Sharpe ratio is statistically significant versus a random baseline.

Method (Efron & Hastie permutation test):
  1. Compute the strategy's Sharpe ratio on the observed return series.
  2. Generate N permutations of the return series (shuffle destroys time-series
     structure → null hypothesis: returns have no predictable order).
  3. Compute the Sharpe on each permuted series.
  4. p-value = fraction of permuted Sharpes >= strategy Sharpe.
  5. Significant if p-value < 0.05.

Triggered:
  - At the end of every backtest run (called from backtest_service.py).
  - Via POST /api/walkforward/run (manual trigger from UI or operator).

Results are stored in the walkforward_results table and surfaced as an
informational alert in the UI (no operational block).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

RISK_FREE_DAILY = 0.0434 / 252        # ~4.34% annual risk-free rate
N_PERMUTATIONS_DEFAULT = 1000
SIGNIFICANCE_THRESHOLD = 0.05


@dataclass
class WalkForwardTestResult:
    strategy_sharpe: float
    benchmark_sharpe_mean: float
    benchmark_sharpe_std: float
    p_value: float
    n_permutations: int
    is_significant: bool
    message: str

    def to_dict(self) -> dict:
        return {
            "strategy_sharpe": round(self.strategy_sharpe, 4),
            "benchmark_sharpe_mean": round(self.benchmark_sharpe_mean, 4),
            "benchmark_sharpe_std": round(self.benchmark_sharpe_std, 4),
            "p_value": round(self.p_value, 4),
            "n_permutations": self.n_permutations,
            "is_significant": self.is_significant,
            "message": self.message,
        }


def run_permutation_test(
    portfolio_values: list[float],
    n_permutations: int = N_PERMUTATIONS_DEFAULT,
    random_seed: Optional[int] = 42,
) -> WalkForwardTestResult:
    """
    Run a permutation significance test on a portfolio value series.

    Args:
        portfolio_values: Ordered list of daily portfolio values (e.g. [100000, 100200, ...]).
        n_permutations: Number of random permutations (default 1000).
        random_seed: For reproducibility.

    Returns:
        WalkForwardTestResult with all statistics.
    """
    if len(portfolio_values) < 10:
        return WalkForwardTestResult(
            strategy_sharpe=0.0,
            benchmark_sharpe_mean=0.0,
            benchmark_sharpe_std=0.0,
            p_value=1.0,
            n_permutations=n_permutations,
            is_significant=False,
            message="Insufficient data for walk-forward test (need >= 10 periods).",
        )

    values = np.array(portfolio_values, dtype=float)
    returns = np.diff(values) / values[:-1]       # daily returns

    strategy_sharpe = _sharpe(returns)

    # Generate null distribution by shuffling returns
    rng = np.random.default_rng(random_seed)
    null_sharpes = np.empty(n_permutations)
    for i in range(n_permutations):
        shuffled = rng.permutation(returns)
        null_sharpes[i] = _sharpe(shuffled)

    p_value = float((null_sharpes >= strategy_sharpe).mean())
    is_significant = p_value < SIGNIFICANCE_THRESHOLD

    message = (
        f"Strategy Sharpe {strategy_sharpe:.3f} is {'statistically significant' if is_significant else 'NOT statistically significant'} "
        f"(p={p_value:.3f}, n_perm={n_permutations}). "
        f"Null distribution: mean={null_sharpes.mean():.3f}, std={null_sharpes.std():.3f}."
    )

    logger.info("Walk-forward test: %s", message)

    return WalkForwardTestResult(
        strategy_sharpe=float(strategy_sharpe),
        benchmark_sharpe_mean=float(null_sharpes.mean()),
        benchmark_sharpe_std=float(null_sharpes.std()),
        p_value=p_value,
        n_permutations=n_permutations,
        is_significant=is_significant,
        message=message,
    )


def persist_walkforward_result(
    db,
    result: WalkForwardTestResult,
    tickers: list[str],
    flow_run_id: Optional[int] = None,
) -> None:
    """Save a WalkForwardTestResult to the database."""
    from app.backend.database.models import WalkForwardResult

    row = WalkForwardResult(
        flow_run_id=flow_run_id,
        strategy_sharpe=result.strategy_sharpe,
        benchmark_sharpe_mean=result.benchmark_sharpe_mean,
        benchmark_sharpe_std=result.benchmark_sharpe_std,
        p_value=result.p_value,
        n_permutations=result.n_permutations,
        is_significant=result.is_significant,
        tickers=tickers,
    )
    db.add(row)
    db.commit()


def get_latest_walkforward_result(db) -> Optional[dict]:
    """Return the most recent walk-forward result from the DB."""
    from app.backend.database.models import WalkForwardResult

    row = db.query(WalkForwardResult).order_by(WalkForwardResult.created_at.desc()).first()
    if not row:
        return None
    return {
        "id": row.id,
        "strategy_sharpe": row.strategy_sharpe,
        "benchmark_sharpe_mean": row.benchmark_sharpe_mean,
        "p_value": row.p_value,
        "is_significant": row.is_significant,
        "n_permutations": row.n_permutations,
        "tickers": row.tickers,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


# ─── Internal helpers ─────────────────────────────────────────────────────────

def _sharpe(returns: np.ndarray) -> float:
    """Annualised Sharpe ratio from daily returns."""
    excess = returns - RISK_FREE_DAILY
    mean = excess.mean()
    std = excess.std()
    if std < 1e-12:
        return 0.0
    return float(np.sqrt(252) * mean / std)
