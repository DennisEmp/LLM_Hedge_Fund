"""
Monte Carlo simulation engine for the AI Hedge Fund.

Provides:
  - GBM price path simulation (simulate_gbm_paths)
  - Correlated portfolio outcome simulation (simulate_portfolio_outcomes)
  - Parametric VaR/CVaR — fast, used by risk manager per position
  - Simulation-based VaR/CVaR — full distribution, used by portfolio manager
  - Kelly criterion position sizing (kelly_position_size)
  - Stress scenario analysis (run_stress_scenarios)
  - Outcome percentile — used by learning system to contextualise outcomes

Design notes:
  - Parametric path is O(1), suitable for per-ticker calls in risk_manager.
  - Full GBM simulation is O(n_sims * n_steps * n_assets), run once at portfolio level.
  - All randomness is reproducible via random_seed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional


# ─── Config ──────────────────────────────────────────────────────────────────

@dataclass
class MCConfig:
    n_simulations: int = 10_000
    horizon_days: int = 30
    confidence_levels: list[float] = field(default_factory=lambda: [0.95, 0.99])
    dt: float = 1.0 / 252          # daily time step (252 trading days/year)
    kelly_fraction: float = 0.25   # fractional Kelly — reduces risk vs full Kelly
    random_seed: Optional[int] = None


# ─── Output models ───────────────────────────────────────────────────────────

@dataclass
class SimulationResult:
    """Full output of a Monte Carlo portfolio simulation."""
    final_returns: np.ndarray       # shape (n_sims,) — portfolio return at horizon
    var_95: float                   # 95% VaR (negative = loss)
    var_99: float
    cvar_95: float                  # CVaR / Expected Shortfall at 95%
    cvar_99: float
    expected_return: float
    volatility: float               # std of simulated returns
    sharpe_ratio: float
    percentile_5: float
    percentile_25: float
    percentile_50: float
    percentile_75: float
    percentile_95: float
    prob_loss: float                # P(return < 0)
    prob_gain_5pct: float           # P(return > +5%)
    prob_loss_5pct: float           # P(return < -5%)

    def to_dict(self) -> dict:
        return {
            "var_95": round(self.var_95, 4),
            "var_99": round(self.var_99, 4),
            "cvar_95": round(self.cvar_95, 4),
            "cvar_99": round(self.cvar_99, 4),
            "expected_return": round(self.expected_return, 4),
            "volatility": round(self.volatility, 4),
            "sharpe_ratio": round(self.sharpe_ratio, 3),
            "percentiles": {
                "p5": round(self.percentile_5, 4),
                "p25": round(self.percentile_25, 4),
                "p50": round(self.percentile_50, 4),
                "p75": round(self.percentile_75, 4),
                "p95": round(self.percentile_95, 4),
            },
            "prob_loss": round(self.prob_loss, 3),
            "prob_gain_5pct": round(self.prob_gain_5pct, 3),
            "prob_loss_5pct": round(self.prob_loss_5pct, 3),
        }


@dataclass
class ParametricRisk:
    """Fast per-position risk metrics (no simulation required)."""
    position_value: float
    daily_vol: float
    annualized_vol: float
    horizon_days: int
    var_95_1d: float        # 1-day VaR at 95%
    var_99_1d: float
    var_95_horizon: float   # horizon VaR at 95% (scaled)
    var_99_horizon: float
    cvar_95_1d: float
    cvar_99_1d: float
    max_position_by_var: float   # max position size s.t. 1-day VaR ≤ var_budget

    def to_dict(self) -> dict:
        return {
            "var_95_1d": round(self.var_95_1d, 2),
            "var_99_1d": round(self.var_99_1d, 2),
            "var_95_horizon": round(self.var_95_horizon, 2),
            "var_99_horizon": round(self.var_99_horizon, 2),
            "cvar_95_1d": round(self.cvar_95_1d, 2),
            "cvar_99_1d": round(self.cvar_99_1d, 2),
            "max_position_by_var": round(self.max_position_by_var, 2),
            "annualized_vol": round(self.annualized_vol, 4),
        }


# ─── Core GBM simulation ─────────────────────────────────────────────────────

def simulate_gbm_paths(
    current_price: float,
    mu: float,
    sigma: float,
    horizon_days: int,
    n_simulations: int = 10_000,
    dt: float = 1.0 / 252,
    random_seed: Optional[int] = None,
) -> np.ndarray:
    """
    Simulate price paths using Geometric Brownian Motion.

    dS = mu*S*dt + sigma*S*dW
    Discrete: S(t+dt) = S(t) * exp((mu - sigma²/2)*dt + sigma*sqrt(dt)*Z)

    Args:
        current_price: Starting price S₀.
        mu: Annualised drift (e.g. 0.10 = 10% expected annual return).
        sigma: Annualised volatility (e.g. 0.25 = 25%).
        horizon_days: Number of trading days to simulate.
        n_simulations: Number of independent paths.
        dt: Time step in years (default 1/252 = 1 trading day).
        random_seed: Optional seed for reproducibility.

    Returns:
        np.ndarray of shape (n_simulations, horizon_days + 1)
        Column 0 = S₀, column T = final price.
    """
    rng = np.random.default_rng(random_seed)

    drift = (mu - 0.5 * sigma ** 2) * dt
    diffusion = sigma * np.sqrt(dt)

    # Standard normal shocks
    Z = rng.standard_normal((n_simulations, horizon_days))

    # Cumulative log returns, prepend zero for t=0
    log_increments = drift + diffusion * Z                          # (n_sims, T)
    log_paths = np.concatenate(
        [np.zeros((n_simulations, 1)), np.cumsum(log_increments, axis=1)],
        axis=1,
    )                                                                # (n_sims, T+1)

    return current_price * np.exp(log_paths)


# ─── Portfolio simulation (correlated GBM) ───────────────────────────────────

def simulate_portfolio_outcomes(
    positions: dict,
    current_prices: dict,
    volatilities: dict,
    horizon_days: int = 30,
    n_simulations: int = 10_000,
    correlation_matrix: Optional[pd.DataFrame] = None,
    mu_overrides: Optional[dict] = None,
    config: Optional[MCConfig] = None,
) -> SimulationResult:
    """
    Simulate correlated portfolio P&L outcomes.

    Args:
        positions: {ticker: {"shares": int, "direction": "long"|"short"}}
        current_prices: {ticker: float}
        volatilities: {ticker: float} — annualised volatility per ticker
        horizon_days: Evaluation horizon in trading days.
        n_simulations: Monte Carlo paths.
        correlation_matrix: pd.DataFrame with tickers as index/columns.
        mu_overrides: Optional per-ticker drift overrides (default 0 = risk-neutral).
        config: MCConfig override.

    Returns:
        SimulationResult with distribution statistics.
    """
    cfg = config or MCConfig(n_simulations=n_simulations, horizon_days=horizon_days)
    rng = np.random.default_rng(cfg.random_seed)

    tickers = list(positions.keys())
    n_assets = len(tickers)

    if n_assets == 0:
        return _build_simulation_result(np.zeros(cfg.n_simulations), cfg.confidence_levels)

    dt = cfg.dt

    # Build correlation sub-matrix
    if (
        correlation_matrix is not None
        and all(t in correlation_matrix.columns for t in tickers)
    ):
        corr_sub = correlation_matrix.loc[tickers, tickers].values.astype(float)
        corr_sub = _ensure_psd(corr_sub)
    else:
        corr_sub = np.eye(n_assets)

    # Cholesky decomposition for correlated draws
    try:
        L = np.linalg.cholesky(corr_sub)
    except np.linalg.LinAlgError:
        L = np.eye(n_assets)

    # Correlated standard normals: (n_sims, n_steps, n_assets)
    Z_indep = rng.standard_normal((cfg.n_simulations, cfg.horizon_days, n_assets))
    Z_corr = Z_indep @ L.T

    # Portfolio initial value
    portfolio_value_0 = sum(
        positions[t].get("shares", 0) * current_prices.get(t, 0.0)
        for t in tickers
    )
    if portfolio_value_0 == 0:
        return _build_simulation_result(np.zeros(cfg.n_simulations), cfg.confidence_levels)

    final_pnl = np.zeros(cfg.n_simulations)

    for i, ticker in enumerate(tickers):
        sigma = float(volatilities.get(ticker, 0.25))
        mu = float((mu_overrides or {}).get(ticker, 0.0))
        shares = int(positions[ticker].get("shares", 0))
        direction = positions[ticker].get("direction", "long")
        current_price = float(current_prices.get(ticker, 0.0))

        if current_price <= 0 or shares == 0:
            continue

        drift = (mu - 0.5 * sigma ** 2) * dt
        diffusion = sigma * np.sqrt(dt)

        # Total log return over horizon: (n_sims,)
        log_returns = drift + diffusion * Z_corr[:, :, i]
        total_log_return = log_returns.sum(axis=1)
        final_prices = current_price * np.exp(total_log_return)

        pnl_per_share = final_prices - current_price
        if direction == "short":
            pnl_per_share = -pnl_per_share

        final_pnl += shares * pnl_per_share

    final_returns = final_pnl / portfolio_value_0
    return _build_simulation_result(final_returns, cfg.confidence_levels)


# ─── Parametric VaR/CVaR (fast, per-position) ────────────────────────────────

def calculate_parametric_risk(
    position_value: float,
    daily_vol: float,
    annualized_vol: float,
    horizon_days: int = 1,
    portfolio_value: float = 0.0,
    var_budget_pct: float = 0.02,   # max 2% of portfolio as 1-day 95% VaR
) -> ParametricRisk:
    """
    Parametric (Gaussian) VaR and CVaR for a single position.

    Uses the Normal distribution approximation:
      VaR(α) = position_value × daily_vol × z_α
      CVaR(α) = position_value × daily_vol × φ(z_α) / (1-α)

    Args:
        position_value: Dollar value of the position.
        daily_vol: Daily return std (not annualised).
        annualized_vol: Annualised vol (for display).
        horizon_days: Holding period for horizon VaR scaling.
        portfolio_value: Total portfolio value (used to compute max_position_by_var).
        var_budget_pct: Max allowed 1-day 95% VaR as fraction of portfolio.

    Returns:
        ParametricRisk with all metrics.
    """
    # Standard normal quantiles and PDF values (pre-computed constants)
    z_95: float = 1.6449   # norm.ppf(0.95)
    z_99: float = 2.3263   # norm.ppf(0.99)
    phi_95: float = 0.1031  # norm.pdf(z_95)  — used for CVaR calculation
    phi_99: float = 0.0267  # norm.pdf(z_99)

    # 1-day VaR (as dollar loss, positive = loss)
    var_95_1d = position_value * daily_vol * z_95
    var_99_1d = position_value * daily_vol * z_99

    # CVaR = E[loss | loss > VaR] = position_value × daily_vol × φ(z) / (1-α)
    cvar_95_1d = position_value * daily_vol * phi_95 / 0.05
    cvar_99_1d = position_value * daily_vol * phi_99 / 0.01

    # Horizon VaR: scale by sqrt(T) (square-root-of-time rule)
    sqrt_t = np.sqrt(horizon_days)
    var_95_horizon = var_95_1d * sqrt_t
    var_99_horizon = var_99_1d * sqrt_t

    # Max position size s.t. 1-day 95% VaR ≤ var_budget_pct × portfolio_value
    if portfolio_value > 0 and daily_vol > 0:
        var_budget_dollar = portfolio_value * var_budget_pct
        max_position_by_var = var_budget_dollar / (daily_vol * z_95)
    else:
        max_position_by_var = position_value  # no constraint applied

    return ParametricRisk(
        position_value=position_value,
        daily_vol=daily_vol,
        annualized_vol=annualized_vol,
        horizon_days=horizon_days,
        var_95_1d=var_95_1d,
        var_99_1d=var_99_1d,
        var_95_horizon=var_95_horizon,
        var_99_horizon=var_99_horizon,
        cvar_95_1d=cvar_95_1d,
        cvar_99_1d=cvar_99_1d,
        max_position_by_var=max_position_by_var,
    )


def calculate_var_cvar(
    returns: np.ndarray,
    confidence_levels: Optional[list[float]] = None,
) -> dict:
    """
    Compute simulation-based VaR and CVaR from a returns array.

    Returns: {"var_95": float, "cvar_95": float, "var_99": float, "cvar_99": float}
    """
    if confidence_levels is None:
        confidence_levels = [0.95, 0.99]

    result = {}
    for cl in confidence_levels:
        label = int(cl * 100)
        cutoff = np.percentile(returns, (1 - cl) * 100)
        tail = returns[returns <= cutoff]
        result[f"var_{label}"] = float(cutoff)
        result[f"cvar_{label}"] = float(tail.mean()) if len(tail) > 0 else float(cutoff)

    return result


# ─── Kelly criterion ──────────────────────────────────────────────────────────

def kelly_position_size(
    signal: str,
    confidence: float,
    avg_win_pct: float = 0.08,
    avg_loss_pct: float = 0.04,
    kelly_fraction: float = 0.25,
    max_allocation: float = 0.20,
) -> float:
    """
    Compute fractional Kelly position size as fraction of portfolio.

    Full Kelly: f* = (p × b − q) / b
    where:
      p  = win probability (derived from confidence)
      q  = 1 − p
      b  = avg_win / avg_loss (reward/risk ratio)

    Args:
        signal: "bullish", "bearish", or "neutral".
        confidence: Agent confidence 0–100.
        avg_win_pct: Expected average win as fraction (default 8%).
        avg_loss_pct: Expected average loss as fraction (default 4%).
        kelly_fraction: Multiplier to scale down full Kelly (default 0.25).
        max_allocation: Hard cap on allocation fraction (default 20%).

    Returns:
        Fraction of portfolio to allocate (0.0 – max_allocation).
    """
    if signal == "neutral" or confidence < 5:
        return 0.0

    # Map confidence [0, 100] → win probability [0.35, 0.85]
    win_prob = 0.35 + (confidence / 100.0) * 0.50
    loss_prob = 1.0 - win_prob

    if avg_loss_pct <= 0:
        return 0.0

    b = avg_win_pct / avg_loss_pct  # payoff ratio

    kelly_full = (win_prob * b - loss_prob) / b
    kelly_size = kelly_full * kelly_fraction

    return float(max(0.0, min(max_allocation, kelly_size)))


# ─── Stress scenarios ─────────────────────────────────────────────────────────

_DEFAULT_SCENARIOS = [
    {"name": "market_crash",        "shock": -0.20, "label": "Market crash (−20%)"},
    {"name": "moderate_correction", "shock": -0.10, "label": "Moderate correction (−10%)"},
    {"name": "mild_pullback",       "shock": -0.05, "label": "Mild pullback (−5%)"},
    {"name": "rally",               "shock": +0.10, "label": "Rally (+10%)"},
    {"name": "strong_rally",        "shock": +0.20, "label": "Strong rally (+20%)"},
]


def run_stress_scenarios(
    positions: dict,
    current_prices: dict,
    scenarios: Optional[list[dict]] = None,
) -> dict:
    """
    Apply instantaneous price shocks to the portfolio.

    Args:
        positions: {ticker: {"shares": int, "direction": "long"|"short"}}
        current_prices: {ticker: float}
        scenarios: list of {"name": str, "shock": float} overrides.

    Returns:
        {scenario_name: {"pnl": float, "pnl_pct": float, "shock": float}}
    """
    active_scenarios = scenarios or _DEFAULT_SCENARIOS
    tickers = list(positions.keys())

    portfolio_value = sum(
        positions[t].get("shares", 0) * current_prices.get(t, 0.0)
        for t in tickers
    )

    results = {}
    for sc in active_scenarios:
        shock = float(sc.get("shock", 0.0))
        pnl = 0.0
        for ticker in tickers:
            shares = int(positions[ticker].get("shares", 0))
            direction = positions[ticker].get("direction", "long")
            price = float(current_prices.get(ticker, 0.0))
            delta = price * shock * shares
            if direction == "short":
                delta = -delta
            pnl += delta

        results[sc["name"]] = {
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl / portfolio_value, 4) if portfolio_value > 0 else 0.0,
            "shock": shock,
            "label": sc.get("label", sc["name"]),
        }

    return results


# ─── Learning system support ─────────────────────────────────────────────────

def outcome_percentile(
    actual_return: float,
    simulated_returns: np.ndarray,
) -> float:
    """
    Return the percentile (0–100) of actual_return within a simulated distribution.

    Used by the learning system to contextualise outcomes:
      - percentile 50 = outcome matched median expectation
      - percentile 5  = outcome was in the worst 5% tail
      - percentile 95 = outcome significantly exceeded expectations

    Args:
        actual_return: Realised return (e.g. 0.08 = +8%).
        simulated_returns: Array of simulated returns from simulate_portfolio_outcomes.

    Returns:
        Percentile as float 0–100.
    """
    return float((simulated_returns <= actual_return).mean() * 100)


def compute_signal_return_distribution(
    signal: str,
    confidence: float,
    current_price: float,
    daily_vol: float,
    horizon_days: int = 30,
    n_simulations: int = 5_000,
    random_seed: Optional[int] = None,
) -> SimulationResult:
    """
    Convert an agent signal + confidence into a return distribution via GBM.

    The signal determines the drift direction:
      bullish  → mu = confidence/100 × annualised_vol  (positive drift)
      bearish  → mu = -confidence/100 × annualised_vol (negative drift)
      neutral  → mu = 0

    This is a lightweight alternative to a full portfolio simulation, useful
    when the learning system needs a prior distribution for a single analyst signal.
    """
    annual_vol = daily_vol * np.sqrt(252)

    if signal == "bullish":
        mu = (confidence / 100.0) * annual_vol
    elif signal == "bearish":
        mu = -(confidence / 100.0) * annual_vol
    else:
        mu = 0.0

    paths = simulate_gbm_paths(
        current_price=current_price,
        mu=mu,
        sigma=annual_vol,
        horizon_days=horizon_days,
        n_simulations=n_simulations,
        random_seed=random_seed,
    )

    # Returns at horizon
    final_returns = (paths[:, -1] - current_price) / current_price
    return _build_simulation_result(final_returns)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _build_simulation_result(
    returns: np.ndarray,
    confidence_levels: Optional[list[float]] = None,
) -> SimulationResult:
    if confidence_levels is None:
        confidence_levels = [0.95, 0.99]

    var_cvar = calculate_var_cvar(returns, confidence_levels)
    mean = float(returns.mean())
    std = float(returns.std())

    return SimulationResult(
        final_returns=returns,
        var_95=var_cvar.get("var_95", 0.0),
        var_99=var_cvar.get("var_99", 0.0),
        cvar_95=var_cvar.get("cvar_95", 0.0),
        cvar_99=var_cvar.get("cvar_99", 0.0),
        expected_return=mean,
        volatility=std,
        sharpe_ratio=(mean / std) if std > 0 else 0.0,
        percentile_5=float(np.percentile(returns, 5)),
        percentile_25=float(np.percentile(returns, 25)),
        percentile_50=float(np.percentile(returns, 50)),
        percentile_75=float(np.percentile(returns, 75)),
        percentile_95=float(np.percentile(returns, 95)),
        prob_loss=float((returns < 0).mean()),
        prob_gain_5pct=float((returns > 0.05).mean()),
        prob_loss_5pct=float((returns < -0.05).mean()),
    )


def _ensure_psd(matrix: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    """Project a symmetric matrix onto the positive semi-definite cone."""
    eigvals, eigvecs = np.linalg.eigh(matrix)
    eigvals = np.maximum(eigvals, epsilon)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T
