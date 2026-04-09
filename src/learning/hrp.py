"""
Hierarchical Risk Parity (HRP) portfolio allocation.

Pure scipy implementation — no riskfolio-lib or other external dependencies.

Algorithm (Lopez de Prado, 2016):
  1. Compute the correlation matrix of asset returns.
  2. Convert to a distance matrix: D_ij = sqrt((1 - rho_ij) / 2).
  3. Hierarchical clustering using Ward linkage (scipy).
  4. Quasi-diagonalise the covariance matrix based on the dendrogram leaf order.
  5. Recursive bisection: assign weights inversely proportional to cluster variance.

The result is a weight vector in (0, 1] that sums to 1.0.
HRP weights are used as an ADDITIONAL cap by the portfolio manager:
  max_allocation_for_ticker = min(kelly_size, hrp_weight[ticker] × hrp_cap_factor)

Only applied when portfolio has ≥ 2 tickers.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

logger = logging.getLogger(__name__)


def compute_hrp_weights(
    returns_df: pd.DataFrame,
    min_observations: int = 20,
) -> dict[str, float]:
    """
    Compute HRP portfolio weights from a returns DataFrame.

    Args:
        returns_df: DataFrame of shape (T, N) where columns are tickers and
                    rows are daily returns. May contain NaN (they are dropped).
        min_observations: Minimum clean rows required; returns equal-weight if fewer.

    Returns:
        Dict {ticker: weight} summing to 1.0. Equal weights if insufficient data
        or if only one ticker is present.
    """
    tickers = list(returns_df.columns)
    n = len(tickers)

    if n < 2:
        return {tickers[0]: 1.0} if n == 1 else {}

    # Drop rows with any NaN
    clean = returns_df.dropna()
    if len(clean) < min_observations:
        logger.warning("HRP: insufficient clean observations (%d < %d). Using equal weights.", len(clean), min_observations)
        eq_w = 1.0 / n
        return {t: eq_w for t in tickers}

    # ── Step 1: Correlation and distance matrix ────────────────────────────
    corr = clean.corr().values                            # (N, N)
    corr = _clip_corr(corr)
    dist = np.sqrt(np.clip((1.0 - corr) / 2.0, 0.0, 1.0))  # (N, N)

    # ── Step 2: Hierarchical clustering ───────────────────────────────────
    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method="ward")
    sort_idx = leaves_list(link)                          # leaf ordering

    # ── Step 3: Quasi-diagonalise covariance ──────────────────────────────
    cov = clean.cov().values                              # (N, N)
    sorted_tickers = [tickers[i] for i in sort_idx]
    cov_sorted = cov[np.ix_(sort_idx, sort_idx)]          # reorder rows+cols

    # ── Step 4: Recursive bisection ───────────────────────────────────────
    weights = _recursive_bisection(cov_sorted, list(range(n)))

    # Re-map to original ticker order
    hrp_weights = {sorted_tickers[i]: float(weights[i]) for i in range(n)}

    # Normalise (guard against floating-point drift)
    total = sum(hrp_weights.values())
    if total > 0:
        hrp_weights = {t: w / total for t, w in hrp_weights.items()}

    return hrp_weights


# ─── Internal helpers ─────────────────────────────────────────────────────────

def _recursive_bisection(cov: np.ndarray, items: list[int]) -> np.ndarray:
    """
    Recursively bisect the cluster tree and assign inverse-variance weights.

    Returns a weight array aligned with `items`.
    """
    n = len(items)
    weights = np.ones(n)

    if n <= 1:
        return weights

    # Split cluster in half
    mid = n // 2
    left = items[:mid]
    right = items[mid:]

    left_idx = list(range(mid))
    right_idx = list(range(mid, n))

    # Cluster variances
    def cluster_var(idx: list[int]) -> float:
        sub_cov = cov[np.ix_(idx, idx)]
        inv_diag = 1.0 / np.diag(sub_cov).clip(min=1e-10)
        inv_diag /= inv_diag.sum()                 # normalised inverse-vol weights
        return float(inv_diag @ sub_cov @ inv_diag)

    var_left = cluster_var(left_idx)
    var_right = cluster_var(right_idx)
    total_var = var_left + var_right

    alpha_left = 1.0 - var_left / total_var   # weight proportional to 1 - relative variance
    alpha_right = 1.0 - var_right / total_var

    # Recurse
    w_left = _recursive_bisection(cov[np.ix_(left_idx, left_idx)], left)
    w_right = _recursive_bisection(cov[np.ix_(right_idx, right_idx)], right)

    weights[left_idx] = alpha_left * w_left
    weights[right_idx] = alpha_right * w_right

    return weights


def _clip_corr(corr: np.ndarray) -> np.ndarray:
    """Clip correlation values to [-1, 1] and set diagonal to 1."""
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr
