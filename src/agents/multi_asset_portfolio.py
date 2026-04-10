"""Multi-Asset Portfolio Manager — Gap 7D.

Manages a unified view of equity + crypto + cash/hedge positions.

Risk budget caps:
  equity   ≤ 60%  of portfolio value
  crypto   ≤ 20%  of portfolio value
  cash/hedge ≥ 20% (minimum reserve)

Guardrails:
  - Portfolio heat ≥ 80%  → block all new trades (heat = Σ|pos|/portfolio)
  - BTC/SPY correlation > 0.70 (stress regime) → reduce all exposure by 30%

Allocation:
  - HRP-inspired inverse-volatility weighting within each asset class bucket

LangGraph node: `run_multi_asset_node(state) → dict`
FastAPI route:  GET /portfolio/multi-asset
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# ─── Budget caps ──────────────────────────────────────────────────────────────
_EQUITY_MAX = 0.60
_CRYPTO_MAX = 0.20
_CASH_MIN   = 0.20
_HEAT_BLOCK = 0.80
_CORR_STRESS_THRESHOLD = 0.70
_CORR_EXPOSURE_SCALAR  = 0.70   # reduce total exposure to 70% when stress

_POLY_BASE = "https://api.polygon.io"
_TIMEOUT   = 10


# ─── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class AssetPosition:
    ticker: str
    asset_class: str          # "equity" | "crypto" | "futures"
    market_value: float       # signed (negative = short / hedge)
    abs_weight: float         # abs(market_value) / portfolio_value


@dataclass
class MultiAssetSnapshot:
    timestamp: datetime
    portfolio_value: float
    # Current allocation breakdown
    equity_weight: float      # 0-1
    crypto_weight: float      # 0-1
    futures_weight: float     # 0-1
    cash_weight: float        # remainder
    # Heat & stress metrics
    portfolio_heat: float     # Σ|pos| / portfolio_value
    heat_blocked: bool        # True when heat ≥ 0.80
    btc_spy_correlation: float
    correlation_stress: bool  # True when |corr| > 0.70
    exposure_scalar: float    # 1.0 or 0.70
    # Positions
    positions: list[AssetPosition] = field(default_factory=list)
    # HRP target weights (ticker → weight)
    hrp_weights: dict = field(default_factory=dict)
    # Violations and notes
    budget_violations: list = field(default_factory=list)
    notes: list = field(default_factory=list)


# ─── Polygon price-history helper ─────────────────────────────────────────────

def _fetch_daily_closes(ticker: str, api_key: str, n: int = 30) -> list[float]:
    """Return last n daily close prices for a ticker."""
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=n + 10)).strftime("%Y-%m-%d")
    try:
        url = f"{_POLY_BASE}/v2/aggs/ticker/{ticker.upper()}/range/1/day/{start}/{end}"
        resp = requests.get(url, params={
            "adjusted": "true", "sort": "asc", "limit": n, "apiKey": api_key,
        }, timeout=_TIMEOUT)
        if resp.status_code == 200:
            results = resp.json().get("results", [])
            return [float(b["c"]) for b in results[-n:]]
    except Exception as exc:
        logger.debug("Price fetch error for %s: %s", ticker, exc)
    return []


# ─── Pure-Python statistics helpers ───────────────────────────────────────────

def _returns(closes: list[float]) -> list[float]:
    """Log returns from close price series."""
    if len(closes) < 2:
        return []
    return [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]


def _pearson_correlation(x: list[float], y: list[float]) -> float:
    """Pearson r between two equal-length series."""
    n = min(len(x), len(y))
    if n < 5:
        return 0.0
    x, y = x[-n:], y[-n:]
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    dx  = math.sqrt(sum((xi - mx) ** 2 for xi in x))
    dy  = math.sqrt(sum((yi - my) ** 2 for yi in y))
    if dx < 1e-12 or dy < 1e-12:
        return 0.0
    return round(num / (dx * dy), 4)


def _std(returns: list[float]) -> float:
    """Population std-dev of a returns series."""
    if not returns:
        return 1.0
    mu = sum(returns) / len(returns)
    variance = sum((r - mu) ** 2 for r in returns) / len(returns)
    return math.sqrt(variance) or 1.0


# ─── HRP helpers (simplified inverse-volatility within class buckets) ─────────

def _hrp_weights_within_class(
    tickers: list[str],
    returns_map: dict[str, list[float]],
) -> dict[str, float]:
    """
    Simplified HRP: inverse-volatility allocation within a single asset class.

    Full HRP requires a covariance matrix + hierarchical clustering — prohibitively
    expensive without numpy. This implementation captures the core insight:
    lower-volatility assets receive higher weight.
    """
    if not tickers:
        return {}
    vols = {}
    for t in tickers:
        rets = returns_map.get(t, [])
        vols[t] = _std(rets)

    inv_vols = {t: 1.0 / vols[t] for t in tickers}
    total = sum(inv_vols.values())
    return {t: round(inv_vols[t] / total, 4) for t in tickers}


# ─── Correlation guard ────────────────────────────────────────────────────────

def _compute_btc_spy_corr(api_key: str) -> float:
    """Compute 30-day BTC/SPY daily return correlation."""
    btc_closes = _fetch_daily_closes("X:BTCUSD", api_key)
    spy_closes  = _fetch_daily_closes("SPY", api_key)
    if not btc_closes or not spy_closes:
        logger.debug("Could not fetch BTC/SPY price history for correlation — using 0.0")
        return 0.0
    btc_rets = _returns(btc_closes)
    spy_rets  = _returns(spy_closes)
    return _pearson_correlation(btc_rets, spy_rets)


# ─── Core portfolio snapshot builder ─────────────────────────────────────────

def build_snapshot(
    positions: list[dict],     # [{ticker, asset_class, market_value}, ...]
    portfolio_value: float,
    api_key: str = "",
    precomputed_corr: Optional[float] = None,
) -> MultiAssetSnapshot:
    """
    Build a MultiAssetSnapshot from a flat position list.

    Args:
        positions: list of dicts with keys ticker, asset_class, market_value.
        portfolio_value: total portfolio NAV (positive float).
        api_key: Polygon API key; used for BTC/SPY correlation fetch.
        precomputed_corr: if provided, skip the live correlation fetch.
    """
    api_key = api_key or os.environ.get("POLYGON_API_KEY", "")

    if portfolio_value <= 0:
        portfolio_value = 1.0  # guard against division by zero

    # ── Build position objects ────────────────────────────────────────────────
    pos_objects: list[AssetPosition] = []
    for p in positions:
        mv = float(p.get("market_value", 0.0))
        pos_objects.append(AssetPosition(
            ticker=p["ticker"],
            asset_class=p.get("asset_class", "equity"),
            market_value=mv,
            abs_weight=abs(mv) / portfolio_value,
        ))

    # ── Allocation per asset class ────────────────────────────────────────────
    equity_val  = sum(abs(p.market_value) for p in pos_objects if p.asset_class == "equity")
    crypto_val  = sum(abs(p.market_value) for p in pos_objects if p.asset_class == "crypto")
    futures_val = sum(abs(p.market_value) for p in pos_objects if p.asset_class == "futures")
    total_invested = equity_val + crypto_val + futures_val

    equity_w  = equity_val  / portfolio_value
    crypto_w  = crypto_val  / portfolio_value
    futures_w = futures_val / portfolio_value
    cash_w    = max(0.0, 1.0 - (total_invested / portfolio_value))

    # ── Portfolio heat ────────────────────────────────────────────────────────
    heat = total_invested / portfolio_value
    heat_blocked = heat >= _HEAT_BLOCK

    # ── BTC/SPY correlation ───────────────────────────────────────────────────
    if precomputed_corr is not None:
        btc_spy_corr = float(precomputed_corr)
    else:
        btc_spy_corr = _compute_btc_spy_corr(api_key)

    corr_stress = abs(btc_spy_corr) > _CORR_STRESS_THRESHOLD
    exposure_scalar = _CORR_EXPOSURE_SCALAR if corr_stress else 1.0

    # ── Budget violations ─────────────────────────────────────────────────────
    violations: list[str] = []
    if equity_w > _EQUITY_MAX:
        violations.append(
            f"equity {equity_w*100:.1f}% > max {_EQUITY_MAX*100:.0f}%"
        )
    if crypto_w > _CRYPTO_MAX:
        violations.append(
            f"crypto {crypto_w*100:.1f}% > max {_CRYPTO_MAX*100:.0f}%"
        )
    if cash_w < _CASH_MIN and heat < _HEAT_BLOCK:
        violations.append(
            f"cash {cash_w*100:.1f}% < min {_CASH_MIN*100:.0f}%"
        )

    # ── HRP weights per asset class ───────────────────────────────────────────
    # Fetch returns for all tickers then compute within-class HRP weights
    returns_map: dict[str, list[float]] = {}
    all_tickers = [p.ticker for p in pos_objects]
    for ticker in set(all_tickers):
        closes = _fetch_daily_closes(ticker, api_key)
        if closes:
            returns_map[ticker] = _returns(closes)

    equity_tickers  = [p.ticker for p in pos_objects if p.asset_class == "equity"]
    crypto_tickers  = [p.ticker for p in pos_objects if p.asset_class == "crypto"]
    futures_tickers = [p.ticker for p in pos_objects if p.asset_class == "futures"]

    hrp_equity  = _hrp_weights_within_class(equity_tickers, returns_map)
    hrp_crypto  = _hrp_weights_within_class(crypto_tickers, returns_map)
    hrp_futures = _hrp_weights_within_class(futures_tickers, returns_map)

    # Scale class-level weights by class budget × exposure_scalar
    merged_hrp: dict[str, float] = {}
    for t, w in hrp_equity.items():
        merged_hrp[t] = round(w * _EQUITY_MAX * exposure_scalar, 4)
    for t, w in hrp_crypto.items():
        merged_hrp[t] = round(w * _CRYPTO_MAX * exposure_scalar, 4)
    for t, w in hrp_futures.items():
        merged_hrp[t] = round(w * (1 - _EQUITY_MAX - _CRYPTO_MAX) * exposure_scalar, 4)

    # ── Notes ─────────────────────────────────────────────────────────────────
    notes: list[str] = []
    if heat_blocked:
        notes.append(f"HEAT GATE: heat={heat*100:.1f}% ≥ 80% — no new positions")
    if corr_stress:
        notes.append(
            f"STRESS REGIME: BTC/SPY corr={btc_spy_corr:.2f} > {_CORR_STRESS_THRESHOLD} "
            f"— exposure scalar {exposure_scalar*100:.0f}%"
        )
    if violations:
        notes.append("Budget violations: " + "; ".join(violations))

    return MultiAssetSnapshot(
        timestamp=datetime.now(timezone.utc),
        portfolio_value=round(portfolio_value, 2),
        equity_weight=round(equity_w, 4),
        crypto_weight=round(crypto_w, 4),
        futures_weight=round(futures_w, 4),
        cash_weight=round(cash_w, 4),
        portfolio_heat=round(heat, 4),
        heat_blocked=heat_blocked,
        btc_spy_correlation=btc_spy_corr,
        correlation_stress=corr_stress,
        exposure_scalar=exposure_scalar,
        positions=pos_objects,
        hrp_weights=merged_hrp,
        budget_violations=violations,
        notes=notes,
    )


# ─── Trade gate ───────────────────────────────────────────────────────────────

def check_trade_allowed(
    snapshot: MultiAssetSnapshot,
    asset_class: str,
    proposed_notional: float = 0.0,
) -> tuple[bool, str]:
    """
    Check whether a new trade in `asset_class` is allowed.

    Returns (allowed, reason).
    """
    if snapshot.heat_blocked:
        return False, f"Portfolio heat {snapshot.portfolio_heat*100:.1f}% ≥ 80% — heat gate active"

    portfolio_value = snapshot.portfolio_value
    proposed_weight = abs(proposed_notional) / portfolio_value if portfolio_value > 0 else 0.0

    if asset_class == "equity":
        if snapshot.equity_weight + proposed_weight > _EQUITY_MAX:
            return False, (
                f"Equity budget exceeded: current {snapshot.equity_weight*100:.1f}% "
                f"+ proposed {proposed_weight*100:.1f}% > {_EQUITY_MAX*100:.0f}%"
            )
    elif asset_class == "crypto":
        if snapshot.crypto_weight + proposed_weight > _CRYPTO_MAX:
            return False, (
                f"Crypto budget exceeded: current {snapshot.crypto_weight*100:.1f}% "
                f"+ proposed {proposed_weight*100:.1f}% > {_CRYPTO_MAX*100:.0f}%"
            )

    if snapshot.correlation_stress:
        return True, (
            f"Allowed with stress caution: BTC/SPY corr={snapshot.btc_spy_correlation:.2f} "
            f"— sizing capped at {snapshot.exposure_scalar*100:.0f}%"
        )

    return True, "Trade allowed"


# ─── ApexState integration ────────────────────────────────────────────────────

def snapshot_to_state_dict(snap: MultiAssetSnapshot) -> dict:
    """Convert MultiAssetSnapshot to ApexState-compatible dict for multi_asset_context field."""
    return {
        "portfolio_heat": snap.portfolio_heat,
        "heat_blocked": snap.heat_blocked,
        "equity_weight": snap.equity_weight,
        "crypto_weight": snap.crypto_weight,
        "futures_weight": snap.futures_weight,
        "cash_weight": snap.cash_weight,
        "btc_spy_correlation": snap.btc_spy_correlation,
        "correlation_stress": snap.correlation_stress,
        "exposure_scalar": snap.exposure_scalar,
        "hrp_weights": snap.hrp_weights,
        "budget_violations": snap.budget_violations,
        "notes": snap.notes,
    }


# ─── LangGraph node ───────────────────────────────────────────────────────────

def run_multi_asset_node(state: dict) -> dict:
    """
    Optional APEX node — runs after Layer 4 (Trader Agent).

    Reads state["positions"] and state["portfolio_value"] to gate the trade.
    If heat is blocked or budget exceeded, overrides trade_proposal direction to "none".
    """
    api_keys = state.get("api_keys") or {}
    api_key  = api_keys.get("POLYGON_API_KEY") or os.environ.get("POLYGON_API_KEY", "")

    positions   = state.get("positions", [])
    port_value  = float(state.get("portfolio_value", 100_000))

    snap = build_snapshot(positions, port_value, api_key=api_key)
    state_dict = snapshot_to_state_dict(snap)

    trade_proposal = dict(state.get("trade_proposal", {}))

    # Gate the proposed trade
    asset_class = state.get("asset_class", "equity")
    kelly_size  = trade_proposal.get("kelly_size", 0.0)
    notional    = kelly_size * port_value

    allowed, reason = check_trade_allowed(snap, asset_class, notional)
    if not allowed:
        logger.warning("Multi-asset gate BLOCKED: %s", reason)
        trade_proposal["direction"] = "none"
        trade_proposal["multi_asset_blocked"] = True
        trade_proposal["multi_asset_reason"]  = reason
    elif snap.correlation_stress:
        # Scale down kelly_size by exposure_scalar
        orig = trade_proposal.get("kelly_size", 0.0)
        trade_proposal["kelly_size"] = round(orig * snap.exposure_scalar, 4)
        trade_proposal["multi_asset_stress_scaled"] = True

    logger.info(
        "Multi-asset: heat=%.2f corr=%.2f equity=%.1f%% crypto=%.1f%% allowed=%s",
        snap.portfolio_heat, snap.btc_spy_correlation,
        snap.equity_weight * 100, snap.crypto_weight * 100, allowed,
    )

    return {
        "multi_asset_context": state_dict,
        "trade_proposal": trade_proposal,
    }
