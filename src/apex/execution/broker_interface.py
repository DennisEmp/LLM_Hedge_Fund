"""Broker Interface — Consiglio 4.

AbstractBroker defines the universal interface for all broker integrations.
APEX never imports PaperExecutor directly — it always calls through this layer.

Current implementations:
  PaperBroker — wraps the existing PaperExecutor from Gap 1 (paper trading)

Future implementations (drop-in, no APEX changes needed):
  AlpacaBroker(AbstractBroker) — Alpaca Markets REST + WebSocket
  IBKRBroker(AbstractBroker)   — Interactive Brokers TWS API
  BinanceBroker(AbstractBroker)— Binance spot/futures (for CryptoAPEX)

Usage in APEX:
    broker: AbstractBroker = state.get("_broker") or PaperBroker()
    fill = broker.submit_order(order)
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Order / Fill data classes
# ---------------------------------------------------------------------------

@dataclass
class Order:
    ticker: str
    direction: str          # "long" | "short"
    quantity: float         # shares / contracts / units
    order_type: str         # "market" | "limit" | "vwap" | "twap"
    limit_price: float = 0.0
    stop_price: float = 0.0
    time_in_force: str = "day"   # "day" | "gtc" | "ioc"
    metadata: dict = field(default_factory=dict)


@dataclass
class Fill:
    order_id: str
    ticker: str
    direction: str
    quantity: float
    fill_price: float
    commission: float
    slippage_bps: float
    filled_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    status: str = "filled"   # "filled" | "partial" | "rejected" | "cancelled"
    message: str = ""


@dataclass
class Position:
    ticker: str
    quantity: float    # positive = long, negative = short
    avg_cost: float
    market_value: float
    unrealised_pnl: float


@dataclass
class BrokerBalance:
    cash: float
    equity: float           # total account value
    buying_power: float
    margin_used: float = 0.0


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class AbstractBroker(ABC):
    """Universal broker interface.

    All APEX layers interact with the broker exclusively through this API.
    Implementations must be thread-safe for APScheduler usage.
    """

    @property
    @abstractmethod
    def broker_type(self) -> str:
        """Return broker identifier string (e.g. 'paper', 'alpaca', 'ibkr')."""

    @abstractmethod
    def submit_order(self, order: Order) -> Fill:
        """Submit an order and return the fill (may be immediate for paper)."""

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order. Returns True if cancelled successfully."""

    @abstractmethod
    def get_positions(self) -> list[Position]:
        """Return current open positions."""

    @abstractmethod
    def get_balance(self) -> BrokerBalance:
        """Return current account balance / equity."""

    @abstractmethod
    def get_order_status(self, order_id: str) -> dict:
        """Return raw order status dict from broker."""

    def stream_fills(self, callback: Callable[[Fill], None]) -> None:
        """Register a callback for real-time fill events.

        Default implementation is a no-op (paper broker polls instead).
        Override in live broker implementations.
        """
        logger.debug("%s does not support fill streaming", self.broker_type)

    def status(self) -> dict:
        """Return broker health/status dict for the /apex/broker/status endpoint."""
        try:
            bal = self.get_balance()
            positions = self.get_positions()
            return {
                "broker_type": self.broker_type,
                "status": "connected",
                "cash": bal.cash,
                "equity": bal.equity,
                "buying_power": bal.buying_power,
                "open_positions": len(positions),
                "positions": [
                    {"ticker": p.ticker, "qty": p.quantity,
                     "avg_cost": p.avg_cost, "upnl": p.unrealised_pnl}
                    for p in positions
                ],
            }
        except Exception as exc:
            return {"broker_type": self.broker_type, "status": "error", "error": str(exc)}


# ---------------------------------------------------------------------------
# PaperBroker — wraps existing PaperExecutor
# ---------------------------------------------------------------------------

class PaperBroker(AbstractBroker):
    """Paper-trading broker backed by the Gap 1 PaperExecutor.

    Maintains an in-memory position ledger so APEX can query positions/balance.
    Portfolio value is initialised from PAPER_PORTFOLIO_VALUE env var (default 100k).
    """

    def __init__(self, initial_portfolio_value: float = 100_000.0) -> None:
        from src.apex.execution.executor import PaperExecutor
        self._executor = PaperExecutor()
        self._cash = initial_portfolio_value
        self._equity = initial_portfolio_value
        self._positions: dict[str, Position] = {}
        self._orders: dict[str, Fill] = {}
        self._order_counter = 0

    @property
    def broker_type(self) -> str:
        return "paper"

    def submit_order(self, order: Order) -> Fill:
        """Execute paper order via PaperExecutor and update ledger."""
        self._order_counter += 1
        order_id = f"PAPER-{self._order_counter:06d}"

        try:
            from src.apex.execution.executor import ExecutionMode
            mode_map = {
                "market": ExecutionMode.MARKET,
                "vwap":   ExecutionMode.VWAP,
                "twap":   ExecutionMode.TWAP,
            }
            mode = mode_map.get(order.order_type, ExecutionMode.MARKET)

            fill_report = self._executor.execute(
                ticker=order.ticker,
                direction=order.direction,
                entry_price=order.limit_price if order.limit_price > 0 else 0.0,
                shares=order.quantity,
                portfolio_value=self._equity,
                execution_mode=mode,
            )

            fill_price = fill_report.fill_price
            commission = fill_report.commission_bps / 10000 * fill_price * order.quantity
            slippage_bps = fill_report.slippage_bps

        except Exception as exc:
            logger.warning("PaperExecutor failed: %s — using limit/market price", exc)
            fill_price = order.limit_price if order.limit_price > 0 else 0.0
            commission = fill_price * order.quantity * 0.0005
            slippage_bps = 5.0

        fill = Fill(
            order_id=order_id,
            ticker=order.ticker,
            direction=order.direction,
            quantity=order.quantity,
            fill_price=fill_price,
            commission=commission,
            slippage_bps=slippage_bps,
        )

        self._update_ledger(fill)
        self._orders[order_id] = fill
        logger.info("PaperBroker fill: %s %s × %.0f @ %.4f (slip=%.1fbps)",
                    order.direction, order.ticker, order.quantity, fill_price, slippage_bps)
        return fill

    def cancel_order(self, order_id: str) -> bool:
        # Paper orders fill immediately — nothing to cancel
        return False

    def get_positions(self) -> list[Position]:
        return list(self._positions.values())

    def get_balance(self) -> BrokerBalance:
        return BrokerBalance(
            cash=self._cash,
            equity=self._equity,
            buying_power=self._cash,
        )

    def get_order_status(self, order_id: str) -> dict:
        fill = self._orders.get(order_id)
        if fill:
            return {"order_id": order_id, "status": fill.status, "fill_price": fill.fill_price}
        return {"order_id": order_id, "status": "not_found"}

    def _update_ledger(self, fill: Fill) -> None:
        """Update in-memory position and cash after a fill."""
        trade_value = fill.fill_price * fill.quantity + fill.commission
        ticker = fill.ticker

        if fill.direction == "long":
            self._cash -= trade_value
            existing = self._positions.get(ticker)
            if existing:
                total_qty = existing.quantity + fill.quantity
                existing.avg_cost = (
                    (existing.avg_cost * existing.quantity + fill.fill_price * fill.quantity)
                    / total_qty
                )
                existing.quantity = total_qty
            else:
                self._positions[ticker] = Position(
                    ticker=ticker,
                    quantity=fill.quantity,
                    avg_cost=fill.fill_price,
                    market_value=trade_value,
                    unrealised_pnl=0.0,
                )
        elif fill.direction == "short":
            self._cash += fill.fill_price * fill.quantity - fill.commission
            if ticker in self._positions:
                pos = self._positions[ticker]
                pos.quantity -= fill.quantity
                if abs(pos.quantity) < 0.001:
                    del self._positions[ticker]

        # Recalculate equity
        self._equity = self._cash + sum(
            p.avg_cost * abs(p.quantity) for p in self._positions.values()
        )
