"""Crypto Regime Node — Gap 7C.

LangGraph node that detects the current crypto market regime using CCXT
and injects it into ApexState.crypto_signals.

Runs alongside futures_context / mtf_analysis (after global_regime,
before analyst_swarm). Uses Binance by default with Coinbase fallback.

CCXT is an optional dependency — the node degrades gracefully if not installed.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def run_crypto_regime_node(state: dict) -> dict:
    """
    APEX Layer 0 — Crypto Regime (Gap 7C).

    Reads: (no ticker dependency — monitors BTC/ETH market-wide)
    Writes: crypto_signals
    Fallback: empty dict (never blocks pipeline)
    """
    try:
        from src.data.assets.crypto import CryptoRegimeDetector

        detector = CryptoRegimeDetector(exchange_id="binance")
        snap = detector.detect_regime(watchlist=["BTC/USDT", "ETH/USDT"])

        signals_dict = {
            "market_regime": snap.market_regime,
            "btc_dominance": snap.btc_dominance,
            "btc_signal": snap.btc_signal,
            "eth_signal": snap.eth_signal,
            "funding_rate_btc": snap.funding_rate_btc,
            "funding_rate_eth": snap.funding_rate_eth,
            "regime_reasoning": snap.regime_reasoning,
            # Per-ticker signals (serialised to avoid dataclass in state)
            "signals": {
                k: {
                    "signal": v.signal,
                    "confidence": v.confidence,
                    "change_24h_pct": v.change_24h_pct,
                    "funding_rate": v.funding_rate,
                    "reasoning": v.reasoning,
                }
                for k, v in snap.signals.items()
            },
        }

        logger.info(
            "Crypto regime: %s | BTC dom=%.1f%% btc=%s eth=%s fr_btc=%.4f",
            snap.market_regime, snap.btc_dominance,
            snap.btc_signal, snap.eth_signal, snap.funding_rate_btc,
        )

        return {"crypto_signals": signals_dict}

    except ImportError:
        logger.debug("ccxt not installed — crypto regime node skipped")
        return {"crypto_signals": {}}
    except Exception as exc:
        logger.warning("Crypto regime node failed (non-fatal): %s", exc)
        return {"crypto_signals": {}}
