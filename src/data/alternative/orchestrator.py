"""Alternative Data Orchestrator — Gap 4E.

Aggregates all alternative data sources (social sentiment, options flow,
web traffic, shipping) into a single composite signal per ticker.

Features:
  - Per-source circuit breaker: 3 consecutive failures → 30-minute disable
  - Rate limiting: minimum interval between calls per source
  - Composite signal: weighted average of available signals
  - Returns AlternativeDataBundle for use by APEX or API endpoints

Usage:
    from src.data.alternative.orchestrator import AlternativeDataOrchestrator
    bundle = AlternativeDataOrchestrator().get_all_signals("AAPL")
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, Any

logger = logging.getLogger(__name__)

# Rate limiting: minimum seconds between fetches per source
_MIN_INTERVAL: dict[str, float] = {
    "social_sentiment": 60.0,   # Reddit/X rate limits
    "options_flow":     30.0,
    "web_traffic":      3600.0, # Monthly data — 1h minimum
    "shipping":         3600.0, # 6h update cycle — 1h minimum
}

# Circuit breaker config
_CB_FAILURE_THRESHOLD = 3     # consecutive failures before disabling
_CB_RECOVERY_SECS = 1800      # 30 minutes cooldown


# ---------------------------------------------------------------------------
# Circuit breaker state (per-source, module-level to persist across calls)
# ---------------------------------------------------------------------------

@dataclass
class _CBState:
    failures: int = 0
    disabled_until: float = 0.0
    last_call: float = 0.0

    def is_disabled(self) -> bool:
        return time.monotonic() < self.disabled_until

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= _CB_FAILURE_THRESHOLD:
            self.disabled_until = time.monotonic() + _CB_RECOVERY_SECS
            logger.warning("Circuit breaker OPEN for source — disabled for 30 min")

    def record_success(self) -> None:
        self.failures = 0
        self.disabled_until = 0.0

    def can_call(self, min_interval: float) -> bool:
        if self.is_disabled():
            return False
        return time.monotonic() - self.last_call >= min_interval


_cb_states: dict[str, _CBState] = {
    "social_sentiment": _CBState(),
    "options_flow":     _CBState(),
    "web_traffic":      _CBState(),
    "shipping":         _CBState(),
}


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class AlternativeDataBundle:
    ticker: str
    timestamp: datetime
    # Per-source snapshots (None if unavailable)
    social_sentiment: Optional[Any] = None
    options_flow: Optional[Any] = None
    web_traffic: Optional[Any] = None
    shipping: Optional[Any] = None   # macro context, not ticker-specific
    # Composite
    composite_signal: str = "neutral"
    composite_confidence: int = 30
    active_sources: list = field(default_factory=list)
    composite_reasoning: str = ""


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

_SIG_SCORE = {"bullish": 1, "neutral": 0, "bearish": -1}

# Source weights for composite signal
_WEIGHTS = {
    "social_sentiment": 0.25,
    "options_flow":     0.40,
    "web_traffic":      0.20,
    "shipping":         0.15,
}


class AlternativeDataOrchestrator:

    def get_all_signals(self, ticker: str) -> AlternativeDataBundle:
        """Fetch all alternative data sources and return a composite bundle."""
        bundle = AlternativeDataBundle(
            ticker=ticker.upper(),
            timestamp=datetime.now(timezone.utc),
        )

        # ── Social sentiment ───────────────────────────────────────────────
        bundle.social_sentiment = self._safe_fetch(
            "social_sentiment",
            lambda: self._get_social(ticker),
        )

        # ── Options flow ───────────────────────────────────────────────────
        bundle.options_flow = self._safe_fetch(
            "options_flow",
            lambda: self._get_options(ticker),
        )

        # ── Web traffic ────────────────────────────────────────────────────
        bundle.web_traffic = self._safe_fetch(
            "web_traffic",
            lambda: self._get_web(ticker),
        )

        # ── Shipping (macro context) ────────────────────────────────────────
        bundle.shipping = self._safe_fetch(
            "shipping",
            lambda: self._get_shipping(),
        )

        # ── Composite signal ────────────────────────────────────────────────
        self._compute_composite(bundle)
        return bundle

    # -----------------------------------------------------------------------
    # Protected fetch with circuit breaker + rate limit
    # -----------------------------------------------------------------------

    def _safe_fetch(self, source: str, fn) -> Optional[Any]:
        cb = _cb_states[source]
        min_iv = _MIN_INTERVAL.get(source, 30.0)

        if cb.is_disabled():
            logger.debug("Source %s circuit breaker open — skipping", source)
            return None

        if not cb.can_call(min_iv):
            return None   # rate limited — will return None silently

        cb.last_call = time.monotonic()
        try:
            result = fn()
            cb.record_success()
            return result
        except Exception as exc:
            logger.warning("Alternative data source %s failed: %s", source, exc)
            cb.record_failure()
            return None

    # -----------------------------------------------------------------------
    # Per-source fetchers
    # -----------------------------------------------------------------------

    def _get_social(self, ticker: str):
        from src.data.alternative.social_sentiment import SocialSentimentEngine
        return SocialSentimentEngine().get(ticker)

    def _get_options(self, ticker: str):
        from src.data.alternative.options_flow import get_options_flow
        return get_options_flow(ticker)

    def _get_web(self, ticker: str):
        from src.data.alternative.web_traffic import get_web_traffic
        return get_web_traffic(ticker)

    def _get_shipping(self):
        from src.data.alternative.shipping import get_shipping_context
        return get_shipping_context()

    # -----------------------------------------------------------------------
    # Composite signal
    # -----------------------------------------------------------------------

    def _compute_composite(self, bundle: AlternativeDataBundle) -> None:
        weighted_sum = 0.0
        total_weight = 0.0
        active: list[str] = []
        reasons: list[str] = []

        source_map = {
            "social_sentiment": bundle.social_sentiment,
            "options_flow":     bundle.options_flow,
            "web_traffic":      bundle.web_traffic,
            "shipping":         bundle.shipping,
        }

        for source, snap in source_map.items():
            if snap is None:
                continue
            signal = getattr(snap, "signal", "neutral")
            confidence = getattr(snap, "confidence", 0)
            w = _WEIGHTS.get(source, 0.25)
            score = _SIG_SCORE.get(signal, 0) * (confidence / 100.0) * w
            weighted_sum += score
            total_weight += w
            active.append(source)
            reasons.append(f"{source}: {signal} ({confidence}%)")

        bundle.active_sources = active

        if not active or total_weight < 1e-9:
            bundle.composite_signal = "neutral"
            bundle.composite_confidence = 0
            bundle.composite_reasoning = "No alternative data available"
            return

        norm = weighted_sum / total_weight
        norm = max(-1.0, min(1.0, norm))

        if norm >= 0.15:
            bundle.composite_signal = "bullish"
            bundle.composite_confidence = min(85, int(35 + norm * 70))
        elif norm <= -0.15:
            bundle.composite_signal = "bearish"
            bundle.composite_confidence = min(85, int(35 + abs(norm) * 70))
        else:
            bundle.composite_signal = "neutral"
            bundle.composite_confidence = 30

        bundle.composite_reasoning = " | ".join(reasons)
