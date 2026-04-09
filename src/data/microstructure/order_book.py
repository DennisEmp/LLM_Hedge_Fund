"""Order Book Snapshot — Level 2 Microstructure Data — Gap 5A.

Connects to Polygon.io WebSocket for real-time quote/trade data,
maintains a local top-5 bid/ask order book, and computes:
  - bid_ask_spread_bps
  - book_imbalance: (bid_top3 - ask_top3) / (bid_top3 + ask_top3)
  - quote_stuffing_score: rapid quote update rate proxy
  - effective_spread: 2 * |trade_price - midpoint|

For backtesting/offline use, a snapshot-only mode is available via
`fetch_order_book_snapshot()` which uses Polygon REST (no WebSocket).
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import requests

logger = logging.getLogger(__name__)

_POLY_BASE = "https://api.polygon.io"
_WS_URI = "wss://socket.polygon.io/stocks"
_SNAPSHOT_TIMEOUT = 10
_QUOTE_STUFFING_WINDOW = 5.0   # seconds
_QUOTE_STUFFING_THRESHOLD = 20  # updates/second threshold
_TOP_N = 5                      # levels to maintain


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class BookLevel:
    price: float
    size: float


@dataclass
class OrderBookSnapshot:
    ticker: str
    timestamp: datetime
    # Top-of-book
    best_bid: float
    best_ask: float
    bid_size: float
    ask_size: float
    # Derived metrics
    mid_price: float
    bid_ask_spread_bps: float        # spread / mid * 10000
    book_imbalance: float            # in [-1, +1]; positive = buy pressure
    quote_stuffing_score: float      # 0-1; high = suspicious quoting activity
    effective_spread_bps: float      # 2*|trade - mid| / mid * 10000
    # Multi-level book (top 5 each side)
    bids: list = field(default_factory=list)   # list of BookLevel, sorted desc
    asks: list = field(default_factory=list)   # list of BookLevel, sorted asc
    # Signal
    signal: str = "neutral"          # "bullish" | "bearish" | "neutral"
    confidence: int = 35


# ---------------------------------------------------------------------------
# Local order book state (used by WebSocket client)
# ---------------------------------------------------------------------------

class _LocalBook:
    """Maintains a minimal top-N bid/ask book updated from streaming quotes."""

    def __init__(self, levels: int = _TOP_N) -> None:
        self._levels = levels
        self._bids: dict[float, float] = {}   # price → size
        self._asks: dict[float, float] = {}
        self._last_trade_price: float = 0.0
        self._last_mid: float = 0.0
        self._quote_times: deque = deque()     # timestamps of recent updates
        self._lock = threading.Lock()

    def update_quote(self, bid_price: float, bid_size: float,
                     ask_price: float, ask_size: float) -> None:
        with self._lock:
            now = time.monotonic()
            self._quote_times.append(now)
            # Purge old timestamps outside window
            cutoff = now - _QUOTE_STUFFING_WINDOW
            while self._quote_times and self._quote_times[0] < cutoff:
                self._quote_times.popleft()

            if bid_price > 0 and bid_size > 0:
                self._bids[bid_price] = bid_size
            if ask_price > 0 and ask_size > 0:
                self._asks[ask_price] = ask_size

            # Keep only top N levels
            if len(self._bids) > self._levels * 2:
                top_bids = sorted(self._bids.keys(), reverse=True)[:self._levels]
                self._bids = {p: self._bids[p] for p in top_bids}
            if len(self._asks) > self._levels * 2:
                top_asks = sorted(self._asks.keys())[:self._levels]
                self._asks = {p: self._asks[p] for p in top_asks}

    def update_trade(self, price: float) -> None:
        with self._lock:
            self._last_trade_price = price

    def snapshot(self) -> Optional[OrderBookSnapshot]:
        with self._lock:
            if not self._bids or not self._asks:
                return None

            sorted_bids = sorted(self._bids.keys(), reverse=True)[:self._levels]
            sorted_asks = sorted(self._asks.keys())[:self._levels]

            best_bid = sorted_bids[0]
            best_ask = sorted_asks[0]
            bid_size = self._bids[best_bid]
            ask_size = self._asks[best_ask]

            mid = (best_bid + best_ask) / 2.0
            spread_bps = ((best_ask - best_bid) / mid * 10000) if mid > 0 else 0.0

            # Book imbalance: top 3 levels
            bid_top3 = sum(self._bids.get(p, 0) for p in sorted_bids[:3])
            ask_top3 = sum(self._asks.get(p, 0) for p in sorted_asks[:3])
            total = bid_top3 + ask_top3
            imbalance = (bid_top3 - ask_top3) / total if total > 0 else 0.0

            # Quote stuffing score
            updates_per_sec = len(self._quote_times) / _QUOTE_STUFFING_WINDOW
            stuffing = min(1.0, updates_per_sec / _QUOTE_STUFFING_THRESHOLD)

            # Effective spread
            if self._last_trade_price > 0 and mid > 0:
                eff_spread_bps = abs(self._last_trade_price - mid) / mid * 2 * 10000
            else:
                eff_spread_bps = spread_bps

            # Signal
            signal, confidence = _classify_book(imbalance, spread_bps, stuffing)

            bids_out = [BookLevel(p, self._bids[p]) for p in sorted_bids]
            asks_out = [BookLevel(p, self._asks[p]) for p in sorted_asks]

            return OrderBookSnapshot(
                ticker="",  # filled by caller
                timestamp=datetime.now(timezone.utc),
                best_bid=best_bid,
                best_ask=best_ask,
                bid_size=bid_size,
                ask_size=ask_size,
                mid_price=round(mid, 4),
                bid_ask_spread_bps=round(spread_bps, 2),
                book_imbalance=round(imbalance, 4),
                quote_stuffing_score=round(stuffing, 4),
                effective_spread_bps=round(eff_spread_bps, 2),
                bids=bids_out,
                asks=asks_out,
                signal=signal,
                confidence=confidence,
            )


# ---------------------------------------------------------------------------
# Signal classification
# ---------------------------------------------------------------------------

def _classify_book(imbalance: float, spread_bps: float, stuffing: float) -> tuple[str, int]:
    """Return (signal, confidence) from order book metrics."""
    score = 0.0

    # Imbalance: strong buy-side pressure = bullish
    if imbalance > 0.3:
        score += 0.4
    elif imbalance > 0.1:
        score += 0.2
    elif imbalance < -0.3:
        score -= 0.4
    elif imbalance < -0.1:
        score -= 0.2

    # Tight spread = liquid/healthy market (slight bullish bias)
    if spread_bps < 5:
        score += 0.1
    elif spread_bps > 20:
        score -= 0.1

    # Quote stuffing = manipulation risk → reduce confidence
    if stuffing > 0.7:
        score *= 0.5  # dampen signal in noisy environment

    score = max(-1.0, min(1.0, score))

    if score >= 0.2:
        return "bullish", min(80, int(45 + score * 70))
    elif score <= -0.2:
        return "bearish", min(80, int(45 + abs(score) * 70))
    return "neutral", 35


# ---------------------------------------------------------------------------
# WebSocket streaming client
# ---------------------------------------------------------------------------

class OrderBookStreamer:
    """Connects to Polygon WebSocket and maintains a live order book.

    Usage (async context):
        streamer = OrderBookStreamer("AAPL", api_key)
        streamer.start()
        ...
        snap = streamer.get_snapshot()
        streamer.stop()
    """

    def __init__(self, ticker: str, api_key: str) -> None:
        self._ticker = ticker.upper()
        self._api_key = api_key
        self._book = _LocalBook()
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    def get_snapshot(self) -> Optional[OrderBookSnapshot]:
        snap = self._book.snapshot()
        if snap:
            snap.ticker = self._ticker
        return snap

    def _run(self) -> None:
        try:
            import websocket  # websocket-client

            def on_message(ws, message):
                self._handle_message(message)

            def on_error(ws, error):
                logger.warning("OrderBook WS error for %s: %s", self._ticker, error)

            def on_close(ws, code, msg):
                logger.info("OrderBook WS closed for %s", self._ticker)

            def on_open(ws):
                import json
                ws.send(json.dumps({"action": "auth", "params": self._api_key}))
                ws.send(json.dumps({
                    "action": "subscribe",
                    "params": f"Q.{self._ticker},T.{self._ticker}",
                }))

            ws = websocket.WebSocketApp(
                _WS_URI,
                on_message=on_message,
                on_error=on_error,
                on_close=on_close,
                on_open=on_open,
            )
            ws.run_forever()
        except ImportError:
            logger.warning("websocket-client not installed — OrderBookStreamer unavailable")
        except Exception as exc:
            logger.warning("OrderBook WS thread failed for %s: %s", self._ticker, exc)

    def _handle_message(self, raw: str) -> None:
        try:
            import json
            events = json.loads(raw)
            for ev in events:
                ev_type = ev.get("ev", "")
                if ev_type == "Q":
                    self._book.update_quote(
                        bid_price=float(ev.get("bp", 0) or 0),
                        bid_size=float(ev.get("bs", 0) or 0),
                        ask_price=float(ev.get("ap", 0) or 0),
                        ask_size=float(ev.get("as", 0) or 0),
                    )
                elif ev_type == "T":
                    self._book.update_trade(float(ev.get("p", 0) or 0))
        except Exception as exc:
            logger.debug("OrderBook WS message parse error: %s", exc)


# ---------------------------------------------------------------------------
# REST snapshot (no WebSocket — for backtesting / offline)
# ---------------------------------------------------------------------------

def fetch_order_book_snapshot(ticker: str, api_key: str = "") -> Optional[OrderBookSnapshot]:
    """Fetch a one-shot order book snapshot via Polygon REST (NBBO + recent trades).

    Falls back to a synthetic snapshot with only spread data if level-2 is unavailable.
    """
    api_key = api_key or os.environ.get("POLYGON_API_KEY", "")
    if not api_key:
        return None

    try:
        # NBBO snapshot
        url = f"{_POLY_BASE}/v2/last/nbbo/{ticker.upper()}"
        resp = requests.get(url, params={"apiKey": api_key}, timeout=_SNAPSHOT_TIMEOUT)
        if resp.status_code != 200:
            return None

        result = resp.json().get("results", {})
        if not result:
            return None

        bid = float(result.get("P", 0) or 0)
        ask = float(result.get("p", 0) or 0)  # Polygon NBBO: P=bid, p=ask (capital vs lower)
        # Polygon v2/last/nbbo: bid=P, bid_size=S, ask=p, ask_size=s
        bid_sz = float(result.get("S", 1) or 1)
        ask_sz = float(result.get("s", 1) or 1)

        if bid <= 0 or ask <= 0 or ask <= bid:
            return None

        mid = (bid + ask) / 2.0
        spread_bps = (ask - bid) / mid * 10000

        # Book imbalance from NBBO sizes
        total = bid_sz + ask_sz
        imbalance = (bid_sz - ask_sz) / total if total > 0 else 0.0

        # Last trade for effective spread
        trade_url = f"{_POLY_BASE}/v2/last/trade/{ticker.upper()}"
        trade_resp = requests.get(trade_url, params={"apiKey": api_key}, timeout=_SNAPSHOT_TIMEOUT)
        last_trade = 0.0
        if trade_resp.status_code == 200:
            t_result = trade_resp.json().get("results", {})
            last_trade = float(t_result.get("p", 0) or 0)

        eff_spread = abs(last_trade - mid) / mid * 2 * 10000 if last_trade > 0 else spread_bps

        signal, confidence = _classify_book(imbalance, spread_bps, 0.0)

        return OrderBookSnapshot(
            ticker=ticker.upper(),
            timestamp=datetime.now(timezone.utc),
            best_bid=bid,
            best_ask=ask,
            bid_size=bid_sz,
            ask_size=ask_sz,
            mid_price=round(mid, 4),
            bid_ask_spread_bps=round(spread_bps, 2),
            book_imbalance=round(imbalance, 4),
            quote_stuffing_score=0.0,  # not computable from REST
            effective_spread_bps=round(eff_spread, 2),
            bids=[BookLevel(bid, bid_sz)],
            asks=[BookLevel(ask, ask_sz)],
            signal=signal,
            confidence=confidence,
        )

    except Exception as exc:
        logger.warning("fetch_order_book_snapshot failed for %s: %s", ticker, exc)
        return None
