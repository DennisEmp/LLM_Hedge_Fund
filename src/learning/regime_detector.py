"""
HMM-based market regime detector.

Uses per-ticker historical price data to fit a Gaussian HMM with 3 hidden states,
then labels each state as Bull, Bear, or High-Volatility based on the posterior
state statistics (mean log-return and volatility of log-returns).

States are identified by comparing:
  - Bull:            highest mean log-return
  - Bear:            lowest mean log-return
  - High Volatility: highest std of log-returns (may overlap with Bear)

The detector is stateless between calls; fitted HMM parameters can be cached
in the `market_regimes` DB table (via `regime_params` JSON column) to avoid
refitting on every run.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Regime label constants — must match regime_config.json keys
BULL = "bull"
BEAR = "bear"
HIGH_VOL = "high_volatility"
UNKNOWN = "unknown"

_REGIME_LABELS = (BULL, BEAR, HIGH_VOL)


@dataclass
class RegimeResult:
    ticker: str
    regime: str                      # "bull" | "bear" | "high_volatility" | "unknown"
    confidence: float                # posterior probability of the current state (0-1)
    consecutive_sessions: int        # how many recent daily bars are in the same state
    state_means: dict[str, float]    # mean log-return per labelled state
    state_stds: dict[str, float]     # std  log-return per labelled state
    serialisable_params: dict        # can be saved to DB regime_params column

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "regime": self.regime,
            "confidence": round(self.confidence, 4),
            "consecutive_sessions": self.consecutive_sessions,
        }


def detect_regime(
    prices_df: pd.DataFrame,
    ticker: str = "UNKNOWN",
    n_states: int = 3,
    min_observations: int = 60,
    cached_params: Optional[dict] = None,
) -> RegimeResult:
    """
    Detect the current market regime from a price DataFrame.

    Args:
        prices_df: DataFrame with at least a 'close' column, dated index.
        ticker: Ticker symbol (for logging / result labelling).
        n_states: Number of HMM hidden states (default 3).
        min_observations: Minimum rows required; returns UNKNOWN if fewer.
        cached_params: Optional dict with previously fitted means/covars to skip
                       refit (fast path). Shape must match current n_states.

    Returns:
        RegimeResult with current regime, confidence, and fitted state statistics.
    """
    from hmmlearn.hmm import GaussianHMM  # lazy import — only needed in full app

    if prices_df is None or len(prices_df) < min_observations:
        logger.warning("Insufficient data for regime detection on %s (%d rows)", ticker, len(prices_df) if prices_df is not None else 0)
        return _unknown_result(ticker)

    # ── Feature engineering ────────────────────────────────────────────────
    close = prices_df["close"].astype(float)
    log_returns = np.log(close / close.shift(1)).dropna().values  # (T,)

    # Rolling 20-day realised volatility (annualised)
    rolling_vol = (
        pd.Series(log_returns).rolling(window=20, min_periods=5).std().fillna(method="bfill").values
    )

    # Observation matrix: [log_return, rolling_vol]
    X = np.column_stack([log_returns, rolling_vol])  # (T, 2)
    X = np.nan_to_num(X, nan=0.0)

    # ── Fit or reload HMM ──────────────────────────────────────────────────
    model = GaussianHMM(
        n_components=n_states,
        covariance_type="diag",
        n_iter=200,
        random_state=42,
        verbose=False,
    )

    try:
        if cached_params:
            # Warm-start: load previously fitted parameters
            model.startprob_ = np.array(cached_params["startprob"])
            model.transmat_ = np.array(cached_params["transmat"])
            model.means_ = np.array(cached_params["means"])
            model.covars_ = np.array(cached_params["covars"])
            model.n_features = 2
        else:
            model.fit(X)
    except Exception as e:
        logger.error("HMM fit failed for %s: %s", ticker, e)
        return _unknown_result(ticker)

    # ── Decode state sequence ──────────────────────────────────────────────
    try:
        state_sequence = model.predict(X)              # (T,)
        posteriors = model.predict_proba(X)            # (T, n_states)
    except Exception as e:
        logger.error("HMM decode failed for %s: %s", ticker, e)
        return _unknown_result(ticker)

    # ── Label states by mean return and volatility ─────────────────────────
    state_mean_returns = model.means_[:, 0]   # mean log-return per state
    state_stds_raw = np.sqrt(model.covars_[:, 0]) if model.covariance_type == "diag" else np.sqrt(model.covars_[:, 0, 0])

    label_map = _label_states(state_mean_returns, state_stds_raw)

    # Current state (last observation)
    current_raw_state = int(state_sequence[-1])
    current_regime = label_map.get(current_raw_state, UNKNOWN)
    current_confidence = float(posteriors[-1, current_raw_state])

    # Count consecutive sessions in current state
    consecutive = 1
    for s in reversed(state_sequence[:-1]):
        if s == current_raw_state:
            consecutive += 1
        else:
            break

    # Build human-readable state stats
    state_means = {label_map.get(i, f"state_{i}"): round(float(state_mean_returns[i]), 6) for i in range(n_states)}
    state_stds = {label_map.get(i, f"state_{i}"): round(float(state_stds_raw[i]), 6) for i in range(n_states)}

    # Serialisable params for DB cache
    serialisable_params = {
        "startprob": model.startprob_.tolist(),
        "transmat": model.transmat_.tolist(),
        "means": model.means_.tolist(),
        "covars": model.covars_.tolist(),
        "label_map": {str(k): v for k, v in label_map.items()},
    }

    return RegimeResult(
        ticker=ticker,
        regime=current_regime,
        confidence=current_confidence,
        consecutive_sessions=consecutive,
        state_means=state_means,
        state_stds=state_stds,
        serialisable_params=serialisable_params,
    )


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _label_states(mean_returns: np.ndarray, stds: np.ndarray) -> dict[int, str]:
    """
    Assign Bull / Bear / High-Volatility labels to HMM states.

    Rules (applied in order, each state gets at most one label):
      1. State with highest mean return  → Bull
      2. State with highest volatility    → High Volatility  (only if not already labelled)
      3. Remaining state                  → Bear
    """
    n = len(mean_returns)
    label_map: dict[int, str] = {}

    # Bull = highest mean return
    bull_idx = int(np.argmax(mean_returns))
    label_map[bull_idx] = BULL

    # High Volatility = highest std among unlabelled states
    remaining = [i for i in range(n) if i not in label_map]
    if remaining:
        hv_idx = max(remaining, key=lambda i: stds[i])
        label_map[hv_idx] = HIGH_VOL

    # Bear = remaining
    for i in range(n):
        if i not in label_map:
            label_map[i] = BEAR

    return label_map


def _unknown_result(ticker: str) -> RegimeResult:
    return RegimeResult(
        ticker=ticker,
        regime=UNKNOWN,
        confidence=0.0,
        consecutive_sessions=0,
        state_means={},
        state_stds={},
        serialisable_params={},
    )


def load_regime_config() -> dict:
    """Load CVaR / Kelly parameters per regime from regime_config.json."""
    import os
    config_path = os.path.join(os.path.dirname(__file__), "regime_config.json")
    with open(config_path) as f:
        return json.load(f)


def get_regime_params(regime: str) -> dict:
    """Return risk parameters for the given regime string."""
    cfg = load_regime_config()
    return cfg.get(regime, cfg["unknown"])
