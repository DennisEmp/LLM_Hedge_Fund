"""Crypto Support — Gap 7C.

CCXT-based multi-exchange data provider for BTC, ETH, and altcoins.
Operates 24/7 independently from equity market hours.

CryptoRegimeDetector signals:
  - BTC dominance > 55%: risk-off → altcoin bearish
  - BTC dominance < 45%: altseason potential
  - Funding rate > 0.05%: overlevered long → correction risk
  - Funding rate < -0.03%: oversold short squeeze potential

ApexState: crypto_signals dict with composite signal per ticker.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

# Supported exchanges (read-only)
_EXCHANGES = ["binance", "coinbase", "kraken"]


@dataclass
class CryptoSignal:
    ticker: str           # e.g. "BTC/USDT"
    price: float
    change_24h_pct: float
    volume_24h: float
    funding_rate: float   # perpetuals only; 0 for spot
    open_interest: float
    btc_dominance: float
    signal: str           # "bullish" | "bearish" | "neutral"
    confidence: int
    reasoning: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class CryptoRegimeSnapshot:
    btc_dominance: float
    btc_signal: str
    eth_signal: str
    funding_rate_btc: float
    funding_rate_eth: float
    market_regime: str    # "risk_on" | "risk_off" | "altseason" | "neutral"
    regime_reasoning: str
    signals: dict = field(default_factory=dict)  # ticker → CryptoSignal
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class CryptoRegimeDetector:
    """Detects crypto market regime using CCXT for multi-exchange data."""

    def __init__(self, exchange_id: str = "binance") -> None:
        self._exchange_id = exchange_id
        self._exchange = None

    def _get_exchange(self):
        if self._exchange is not None:
            return self._exchange
        try:
            import ccxt
            ex_class = getattr(ccxt, self._exchange_id)
            self._exchange = ex_class({"enableRateLimit": True})
            return self._exchange
        except ImportError:
            logger.warning("ccxt not installed — crypto support unavailable. Install: pip install ccxt")
            return None
        except Exception as exc:
            logger.warning("CCXT exchange init failed: %s", exc)
            return None

    def get_ticker_signal(self, symbol: str = "BTC/USDT") -> Optional[CryptoSignal]:
        ex = self._get_exchange()
        if ex is None:
            return None
        try:
            ticker = ex.fetch_ticker(symbol)
            price = float(ticker.get("last") or 0)
            change_pct = float(ticker.get("percentage") or 0)
            volume = float(ticker.get("quoteVolume") or 0)

            # Funding rate (perpetual markets)
            funding_rate = 0.0
            try:
                perp_symbol = symbol.replace("/USDT", "/USDT:USDT")
                fr_data = ex.fetch_funding_rate(perp_symbol)
                funding_rate = float(fr_data.get("fundingRate") or 0)
            except Exception:
                pass

            # Open interest
            open_interest = 0.0
            try:
                oi_data = ex.fetch_open_interest(symbol.replace("/USDT", "/USDT:USDT"))
                open_interest = float(oi_data.get("openInterest") or 0)
            except Exception:
                pass

            signal, confidence, reason = self._classify(change_pct, funding_rate)

            return CryptoSignal(
                ticker=symbol,
                price=round(price, 4),
                change_24h_pct=round(change_pct, 3),
                volume_24h=round(volume, 0),
                funding_rate=round(funding_rate, 6),
                open_interest=round(open_interest, 0),
                btc_dominance=0.0,  # set at regime level
                signal=signal,
                confidence=confidence,
                reasoning=reason,
            )
        except Exception as exc:
            logger.debug("Crypto ticker fetch failed for %s: %s", symbol, exc)
            return None

    def detect_regime(self, watchlist: list[str] | None = None) -> CryptoRegimeSnapshot:
        watchlist = watchlist or ["BTC/USDT", "ETH/USDT"]
        signals: dict[str, CryptoSignal] = {}

        for sym in watchlist:
            sig = self.get_ticker_signal(sym)
            if sig:
                signals[sym] = sig

        # BTC dominance (approximation — ideally from CoinGecko)
        btc_dominance = self._estimate_btc_dominance(signals)

        btc_sig = signals.get("BTC/USDT")
        eth_sig = signals.get("ETH/USDT")
        funding_btc = btc_sig.funding_rate if btc_sig else 0.0
        funding_eth = eth_sig.funding_rate if eth_sig else 0.0

        # Regime detection
        regime, reason = self._detect_market_regime(
            btc_dominance, funding_btc, funding_eth,
            btc_sig.signal if btc_sig else "neutral",
        )

        # Inject btc_dominance into all signals
        for sig in signals.values():
            sig.btc_dominance = btc_dominance

        return CryptoRegimeSnapshot(
            btc_dominance=round(btc_dominance, 2),
            btc_signal=btc_sig.signal if btc_sig else "neutral",
            eth_signal=eth_sig.signal if eth_sig else "neutral",
            funding_rate_btc=funding_btc,
            funding_rate_eth=funding_eth,
            market_regime=regime,
            regime_reasoning=reason,
            signals={k: v for k, v in signals.items()},
        )

    def _classify(self, change_24h: float, funding_rate: float) -> tuple[str, int, str]:
        reasons = []
        score = 0.0

        if change_24h > 3:
            score += 0.4; reasons.append(f"+{change_24h:.1f}% 24h")
        elif change_24h > 1:
            score += 0.2; reasons.append(f"+{change_24h:.1f}% 24h (moderate)")
        elif change_24h < -3:
            score -= 0.4; reasons.append(f"{change_24h:.1f}% 24h sell-off")
        elif change_24h < -1:
            score -= 0.2

        if funding_rate > 0.05:
            score -= 0.3; reasons.append(f"Funding {funding_rate*100:.3f}% — overlevered long")
        elif funding_rate < -0.03:
            score += 0.2; reasons.append("Negative funding — short squeeze potential")

        score = max(-1.0, min(1.0, score))
        if score >= 0.2:
            return "bullish", min(75, int(40 + score * 60)), "; ".join(reasons)
        elif score <= -0.2:
            return "bearish", min(75, int(40 + abs(score) * 60)), "; ".join(reasons)
        return "neutral", 30, "; ".join(reasons) or "Neutral crypto conditions"

    def _estimate_btc_dominance(self, signals: dict) -> float:
        """Rough BTC dominance estimate from volume ratios."""
        if "BTC/USDT" not in signals:
            return 50.0
        btc_vol = signals["BTC/USDT"].volume_24h
        total = sum(s.volume_24h for s in signals.values())
        if total <= 0:
            return 50.0
        return round(btc_vol / total * 100, 1)

    def _detect_market_regime(self, btc_dom: float, fr_btc: float,
                               fr_eth: float, btc_signal: str) -> tuple[str, str]:
        if btc_dom > 55:
            return "risk_off", f"BTC dominance {btc_dom:.0f}% > 55% — altcoin risk-off"
        if btc_dom < 45:
            return "altseason", f"BTC dominance {btc_dom:.0f}% < 45% — altseason potential"
        if fr_btc > 0.05 or fr_eth > 0.05:
            return "risk_off", f"High funding rates ({fr_btc*100:.3f}%) — correction risk"
        if btc_signal == "bullish" and fr_btc < 0.03:
            return "risk_on", "BTC bullish with moderate funding — healthy uptrend"
        return "neutral", "Mixed crypto signals"
