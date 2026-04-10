"""Futures Context Provider — Gap 7B.

Tracks equity index and commodity futures via Polygon.io to provide
macro context for L0 GlobalRegimeDetector.

Contracts monitored:
  ES  — E-mini S&P 500  (proxy for broad market)
  NQ  — E-mini Nasdaq   (proxy for tech)
  CL  — Crude Oil       (energy sector proxy)
  GC  — Gold            (risk-off proxy)

Outputs injected into ApexState.futures_context and L0 global_regime:
  - es_trend_4h: 4H price structure
  - globex_overnight_move: ES % move in overnight session (pre-market bias)
  - futures_premium: ES futures vs SPY cash (contango/backwardation)
  - nq_bias: NQ 4H trend
  - cl_trend: CL trend
  - gc_trend: GC trend (risk-off if rising)

Also provides HedgeCalculator for portfolio beta hedging suggestions.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests

logger = logging.getLogger(__name__)

_POLY_BASE = "https://api.polygon.io"
_TIMEOUT = 10

# Polygon futures tickers (continuous contracts)
_FUTURES_TICKERS = {
    "es": "ES1!",    # E-mini S&P 500 (may vary by data provider)
    "nq": "NQ1!",
    "cl": "CL1!",
    "gc": "GC1!",
}

# Alternative: use ETF proxies when futures data unavailable
_ETF_PROXIES = {
    "es": "SPY",
    "nq": "QQQ",
    "cl": "USO",
    "gc": "GLD",
}


@dataclass
class FuturesContext:
    timestamp: datetime
    # ES (S&P 500)
    es_price: float
    es_trend_4h: str           # "uptrend" | "downtrend" | "ranging"
    globex_overnight_move: float  # % change in overnight Globex session
    futures_premium: float        # (futures - cash) / cash — positive = contango
    # NQ (Nasdaq)
    nq_price: float
    nq_bias: str               # "bullish" | "bearish" | "neutral"
    # CL (Crude Oil)
    cl_price: float
    cl_trend: str              # "bullish" | "bearish" | "neutral"
    # GC (Gold)
    gc_price: float
    gc_trend: str              # "bullish" | "bearish" | "neutral"
    # Composite
    risk_on: bool              # ES + NQ bullish AND GC not rising aggressively
    overnight_bias: str        # "bullish" | "bearish" | "neutral" — pre-market edge
    macro_notes: list = field(default_factory=list)


def _get_recent_bars(ticker: str, api_key: str, multiplier: int = 4,
                     timespan: str = "hour", n: int = 20) -> list[dict]:
    """Fetch recent bars for a ticker (supports both equity and futures format)."""
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=5)).strftime("%Y-%m-%d")
    try:
        url = f"{_POLY_BASE}/v2/aggs/ticker/{ticker}/range/{multiplier}/{timespan}/{start}/{end}"
        resp = requests.get(url, params={
            "adjusted": "true", "sort": "asc",
            "limit": n, "apiKey": api_key,
        }, timeout=_TIMEOUT)
        if resp.status_code == 200:
            return resp.json().get("results", [])
        # Fallback to ETF proxy ticker if futures not available
        return []
    except Exception as exc:
        logger.debug("Futures bars error for %s: %s", ticker, exc)
        return []


def _simple_trend(bars: list[dict]) -> str:
    """Determine trend from last bars using close prices."""
    if len(bars) < 4:
        return "ranging"
    closes = [b["c"] for b in bars[-6:]]
    # Simple: 3 consecutive closes trending
    up = sum(1 for i in range(1, len(closes)) if closes[i] > closes[i-1])
    down = sum(1 for i in range(1, len(closes)) if closes[i] < closes[i-1])
    if up >= 4:
        return "uptrend"
    elif down >= 4:
        return "downtrend"
    return "ranging"


def _trend_to_bias(trend: str) -> str:
    m = {"uptrend": "bullish", "downtrend": "bearish", "ranging": "neutral"}
    return m.get(trend, "neutral")


def get_futures_context(api_key: str = "") -> FuturesContext:
    """Fetch and compute futures context. Uses ETF proxies as fallback."""
    api_key = api_key or os.environ.get("POLYGON_API_KEY", "")

    notes: list[str] = []

    def _fetch_with_fallback(key: str) -> list[dict]:
        bars = _get_recent_bars(_FUTURES_TICKERS[key], api_key)
        if not bars:
            bars = _get_recent_bars(_ETF_PROXIES[key], api_key)
            if bars:
                notes.append(f"{key.upper()}: using ETF proxy {_ETF_PROXIES[key]}")
        return bars

    # ES
    es_bars = _fetch_with_fallback("es")
    es_trend = _simple_trend(es_bars)
    es_price = float(es_bars[-1]["c"]) if es_bars else 0.0
    es_open = float(es_bars[-1]["o"]) if es_bars else 0.0  # proxy for overnight open

    # Overnight move: last bar open vs close (rough proxy — ideally use pre-market data)
    overnight_move = ((es_price - es_open) / es_open * 100) if es_open > 0 else 0.0

    # Futures premium: if we have futures and cash data (simplified: treat as 0 for ETF)
    futures_premium = 0.0

    if abs(overnight_move) > 1.0:
        bias = "bullish" if overnight_move > 0 else "bearish"
        notes.append(f"ES overnight: {overnight_move:+.2f}% → {bias}")
    else:
        bias = "neutral"

    # NQ
    nq_bars = _fetch_with_fallback("nq")
    nq_trend = _simple_trend(nq_bars)
    nq_price = float(nq_bars[-1]["c"]) if nq_bars else 0.0
    nq_bias = _trend_to_bias(nq_trend)

    # CL
    cl_bars = _fetch_with_fallback("cl")
    cl_trend_str = _simple_trend(cl_bars)
    cl_price = float(cl_bars[-1]["c"]) if cl_bars else 0.0
    cl_trend = _trend_to_bias(cl_trend_str)
    if cl_trend == "bullish":
        notes.append("Crude oil rising — energy cost pressure")

    # GC (Gold — risk-off gauge)
    gc_bars = _fetch_with_fallback("gc")
    gc_trend_str = _simple_trend(gc_bars)
    gc_price = float(gc_bars[-1]["c"]) if gc_bars else 0.0
    gc_trend = _trend_to_bias(gc_trend_str)
    if gc_trend == "bullish":
        notes.append("Gold rising — risk-off signal")

    # Risk-on composite
    risk_on = (es_trend in ("uptrend", "ranging") and
               nq_trend != "downtrend" and
               gc_trend != "bullish")

    return FuturesContext(
        timestamp=datetime.now(timezone.utc),
        es_price=round(es_price, 2),
        es_trend_4h=es_trend,
        globex_overnight_move=round(overnight_move, 3),
        futures_premium=round(futures_premium, 4),
        nq_price=round(nq_price, 2),
        nq_bias=nq_bias,
        cl_price=round(cl_price, 2),
        cl_trend=cl_trend,
        gc_price=round(gc_price, 2),
        gc_trend=gc_trend,
        risk_on=risk_on,
        overnight_bias=bias,
        macro_notes=notes,
    )


def futures_to_state_dict(ctx: FuturesContext) -> dict:
    """Convert FuturesContext to ApexState.futures_context dict."""
    return {
        "es_trend_4h": ctx.es_trend_4h,
        "globex_overnight_move": ctx.globex_overnight_move,
        "futures_premium": ctx.futures_premium,
        "nq_bias": ctx.nq_bias,
        "cl_trend": ctx.cl_trend,
        "gc_trend": ctx.gc_trend,
        "risk_on": ctx.risk_on,
        "overnight_bias": ctx.overnight_bias,
        "macro_notes": ctx.macro_notes,
    }


# ---------------------------------------------------------------------------
# HedgeCalculator — Consiglio 4 companion
# ---------------------------------------------------------------------------

@dataclass
class HedgeSuggestion:
    reason: str
    instrument: str         # e.g. "ES" futures
    action: str             # "short"
    contracts_needed: float
    beta_excess: float
    estimated_notional: float
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class HedgeCalculator:
    """Suggests (but never executes) futures hedges when portfolio beta is elevated."""

    ES_MULTIPLIER = 50.0   # $50 per point for E-mini S&P 500

    def suggest_hedge(
        self,
        portfolio_value: float,
        portfolio_beta: float,
        es_price: float,
        circuit_breaker_level: str,  # "green" | "yellow" | "orange" | "red"
        db=None,
    ) -> Optional[HedgeSuggestion]:
        """Return a hedge suggestion if conditions are met, else None."""
        if portfolio_beta <= 1.2 or circuit_breaker_level == "green":
            return None

        beta_excess = portfolio_beta - 1.0
        if es_price <= 0:
            return None

        notional_to_hedge = portfolio_value * beta_excess
        contracts = notional_to_hedge / (es_price * self.ES_MULTIPLIER)

        suggestion = HedgeSuggestion(
            reason=(
                f"Portfolio beta {portfolio_beta:.2f} > 1.2 with "
                f"circuit breaker at {circuit_breaker_level}"
            ),
            instrument="ES",
            action="short",
            contracts_needed=round(contracts, 2),
            beta_excess=round(beta_excess, 3),
            estimated_notional=round(notional_to_hedge, 0),
        )

        if db is not None:
            self._save(db, suggestion)

        return suggestion

    def _save(self, db, suggestion: HedgeSuggestion) -> None:
        try:
            from app.backend.database.models import HedgeSuggestionRecord
            db.add(HedgeSuggestionRecord(
                instrument=suggestion.instrument,
                action=suggestion.action,
                contracts_needed=suggestion.contracts_needed,
                beta_excess=suggestion.beta_excess,
                estimated_notional=suggestion.estimated_notional,
                reason=suggestion.reason,
            ))
            db.commit()
        except Exception as exc:
            logger.debug("HedgeSuggestion DB save failed: %s", exc)
            try:
                db.rollback()
            except Exception:
                pass
