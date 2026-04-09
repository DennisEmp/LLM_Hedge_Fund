"""Cost Engine — aggregates all trade friction costs.

total_cost = slippage + commission + spread + market_impact

Integrates with BacktestEngine via ``set_total_costs_bps()`` to produce:
  - gross_sharpe  : performance before costs
  - net_sharpe    : after cost drag
  - realistic_sharpe : net_sharpe with regime-overfitting penalty
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class TradeCost:
    """Full cost breakdown for a single trade."""

    ticker: str
    quantity: int
    price: float
    slippage_bps: float       = 0.0    # from slippage model
    commission_bps: float     = 0.0    # broker commission
    spread_bps: float         = 0.0    # bid-ask spread cost
    market_impact_bps: float  = 0.0    # temporary price impact

    @property
    def total_bps(self) -> float:
        return self.slippage_bps + self.commission_bps + self.spread_bps + self.market_impact_bps

    @property
    def total_dollars(self) -> float:
        notional = self.price * self.quantity
        return notional * (self.total_bps / 10_000.0)


class CostEngine:
    """Aggregates trade-level costs and computes portfolio-level cost drag.

    Designed to be used alongside BacktestEngine:

        engine = BacktestEngine(...)
        cost_eng = CostEngine(initial_capital=100_000)
        # on every trade:
        cost_eng.add_trade_cost(TradeCost(...))
        # at end of backtest:
        engine.set_total_costs_bps(cost_eng.total_cost_bps())

    Parameters
    ----------
    initial_capital : float
        Starting portfolio value used to express costs as bps of portfolio.
    commission_per_share : float
        Flat per-share commission in dollars (used if not embedded in slippage).
    spread_bps : float
        Default half-spread cost in basis points.
    """

    def __init__(
        self,
        initial_capital: float = 100_000.0,
        commission_per_share: float = 0.005,
        spread_bps: float = 4.0,
    ) -> None:
        self._initial_capital = initial_capital
        self._commission_per_share = commission_per_share
        self._spread_bps = spread_bps
        self._trade_costs: list[TradeCost] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_trade_cost(self, cost: TradeCost) -> None:
        self._trade_costs.append(cost)

    def add_fill(
        self,
        ticker: str,
        quantity: int,
        price: float,
        slippage_bps: float,
        commission_dollars: Optional[float] = None,
    ) -> TradeCost:
        """Convenience method — create and record a TradeCost from a FillReport."""
        notional = price * abs(quantity)
        commission_bps = (
            (commission_dollars / notional * 10_000.0)
            if commission_dollars and notional > 0
            else (self._commission_per_share * abs(quantity) / notional * 10_000.0 if notional > 0 else 0.0)
        )
        tc = TradeCost(
            ticker=ticker,
            quantity=abs(quantity),
            price=price,
            slippage_bps=slippage_bps,
            commission_bps=commission_bps,
            spread_bps=self._spread_bps,
            market_impact_bps=slippage_bps * 0.3,  # 30 % of slippage is permanent impact
        )
        self.add_trade_cost(tc)
        return tc

    def total_cost_dollars(self) -> float:
        return sum(c.total_dollars for c in self._trade_costs)

    def total_cost_bps(self) -> float:
        """Total cost expressed in bps of initial_capital."""
        if self._initial_capital <= 0:
            return 0.0
        return self.total_cost_dollars() / self._initial_capital * 10_000.0

    def per_trade_avg_bps(self) -> float:
        if not self._trade_costs:
            return 0.0
        return sum(c.total_bps for c in self._trade_costs) / len(self._trade_costs)

    def summary(self) -> dict:
        return {
            "trade_count": len(self._trade_costs),
            "total_cost_dollars": round(self.total_cost_dollars(), 2),
            "total_cost_bps": round(self.total_cost_bps(), 2),
            "per_trade_avg_bps": round(self.per_trade_avg_bps(), 2),
            "cost_breakdown": {
                "slippage_bps": round(
                    sum(c.slippage_bps * c.price * c.quantity for c in self._trade_costs)
                    / max(self._initial_capital, 1) * 10_000, 2
                ),
                "commission_bps": round(
                    sum(c.commission_bps * c.price * c.quantity / 10_000 for c in self._trade_costs)
                    / max(self._initial_capital, 1) * 10_000, 2
                ),
                "spread_bps": round(
                    sum(c.spread_bps * c.price * c.quantity / 10_000 for c in self._trade_costs)
                    / max(self._initial_capital, 1) * 10_000, 2
                ),
                "market_impact_bps": round(
                    sum(c.market_impact_bps * c.price * c.quantity / 10_000 for c in self._trade_costs)
                    / max(self._initial_capital, 1) * 10_000, 2
                ),
            },
        }

    def reset(self) -> None:
        self._trade_costs.clear()
