"""APEX Paper Executor — simulates order execution with realistic fill pricing.

Supports three execution modes:
  - market  : immediate fill at slippage-adjusted price
  - vwap    : fills evenly over N slices, adding random intraday noise
  - twap    : time-weighted average, uniform price improvement assumed

Every execution returns a FillReport containing:
  fill_price, estimated_slippage, actual_slippage, commission_cost,
  execution_mode, quantity, ticker, direction.
"""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from .slippage_model import (
    CompositeSlippage,
    SlippageSide,
    SlippageEstimate,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums / constants
# ---------------------------------------------------------------------------

class ExecutionMode(str, Enum):
    MARKET = "market"
    VWAP   = "vwap"
    TWAP   = "twap"


_COMMISSION_PER_SHARE = 0.005   # $0.005 / share (typical retail)
_VWAP_SLICES = 10               # number of sub-fills for VWAP simulation
_VWAP_INTRADAY_SIGMA = 0.0003   # ±0.03 % per slice for noise simulation


# ---------------------------------------------------------------------------
# FillReport
# ---------------------------------------------------------------------------

@dataclass
class FillReport:
    """Result of a single executed order."""

    ticker: str
    direction: str               # "long" or "short"
    quantity: int
    order_price: float           # mid-price at decision time
    fill_price: float            # actual fill after slippage
    estimated_slippage: float    # slippage_dollars from model
    actual_slippage: float       # abs(fill_price - order_price) * qty
    commission_cost: float       # brokerage commission in dollars
    execution_mode: ExecutionMode
    slippage_bps: float
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def total_cost(self) -> float:
        return self.actual_slippage + self.commission_cost

    @property
    def net_price_impact_bps(self) -> float:
        """Total cost expressed in bps of the notional value."""
        notional = self.order_price * self.quantity
        return (self.total_cost / notional * 10_000.0) if notional > 0 else 0.0


# ---------------------------------------------------------------------------
# PaperExecutor
# ---------------------------------------------------------------------------

class PaperExecutor:
    """Simulated order execution engine for paper trading / backtesting.

    Parameters
    ----------
    slippage_model : optional
        Any object with an ``estimate(price, qty, side, **kw) -> SlippageEstimate``
        method.  Defaults to CompositeSlippage.
    commission_per_share : float
        Flat per-share commission in dollars.
    default_mode : ExecutionMode
        Fallback mode when execution_mode is not in ApexState.
    """

    def __init__(
        self,
        slippage_model=None,
        commission_per_share: float = _COMMISSION_PER_SHARE,
        default_mode: ExecutionMode = ExecutionMode.MARKET,
    ) -> None:
        self._slip = slippage_model or CompositeSlippage()
        self._commission = commission_per_share
        self._default_mode = default_mode

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(
        self,
        ticker: str,
        direction: str,
        quantity: int,
        price: float,
        mode: Optional[ExecutionMode | str] = None,
        **slip_kwargs,
    ) -> FillReport:
        """Execute a paper order and return a FillReport.

        Parameters
        ----------
        ticker : str
        direction : "long" or "short"
        quantity : int (positive)
        price : float — mid-price at decision time
        mode : ExecutionMode or str — "market" / "vwap" / "twap"
        **slip_kwargs : forwarded to the slippage model (e.g. adv=, volatility=)
        """
        qty = abs(quantity)
        side = SlippageSide.BUY if direction == "long" else SlippageSide.SELL

        exec_mode = ExecutionMode(mode) if mode else self._default_mode

        if exec_mode == ExecutionMode.MARKET:
            fill_price = self._market_fill(price, qty, side, slip_kwargs)
        elif exec_mode == ExecutionMode.VWAP:
            fill_price = self._vwap_fill(price, qty, side, slip_kwargs)
        else:  # TWAP
            fill_price = self._twap_fill(price, qty, side, slip_kwargs)

        # Estimate from model for comparison
        est: SlippageEstimate = self._slip.estimate(price, qty, side, **slip_kwargs)
        estimated_slippage = est.slippage_dollars
        actual_slippage = abs(fill_price - price) * qty
        commission = self._commission * qty

        report = FillReport(
            ticker=ticker,
            direction=direction,
            quantity=qty,
            order_price=price,
            fill_price=fill_price,
            estimated_slippage=estimated_slippage,
            actual_slippage=actual_slippage,
            commission_cost=commission,
            execution_mode=exec_mode,
            slippage_bps=est.slippage_bps,
        )
        logger.debug(
            "PaperExecutor fill: %s %s×%s @ %.4f (mode=%s slip_bps=%.1f)",
            ticker, direction, qty, fill_price, exec_mode.value, est.slippage_bps,
        )
        return report

    # ------------------------------------------------------------------
    # Execution simulation helpers
    # ------------------------------------------------------------------

    def _market_fill(
        self, price: float, qty: int, side: SlippageSide, kwargs: dict
    ) -> float:
        est = self._slip.estimate(price, qty, side, **kwargs)
        return est.fill_price

    def _vwap_fill(
        self, price: float, qty: int, side: SlippageSide, kwargs: dict
    ) -> float:
        """Simulate VWAP by averaging N slices with intraday noise."""
        slice_fills = []
        for _ in range(_VWAP_SLICES):
            noise = random.gauss(0.0, _VWAP_INTRADAY_SIGMA)
            slice_price = price * (1.0 + noise)
            est = self._slip.estimate(slice_price, max(qty // _VWAP_SLICES, 1), side, **kwargs)
            slice_fills.append(est.fill_price)
        return sum(slice_fills) / len(slice_fills)

    def _twap_fill(
        self, price: float, qty: int, side: SlippageSide, kwargs: dict
    ) -> float:
        """TWAP — assume uniform price improvement: half of full slippage."""
        est = self._slip.estimate(price, qty, side, **kwargs)
        mid = (price + est.fill_price) / 2.0
        return mid

    # ------------------------------------------------------------------
    # Integration with trader_agent.py L4
    # ------------------------------------------------------------------

    def integrate_with_trade_proposal(
        self,
        trade_proposal: dict,
        ticker: str,
        portfolio_value: float,
        execution_mode: Optional[str] = None,
        **slip_kwargs,
    ) -> tuple[dict, FillReport]:
        """Apply slippage to a trade_proposal and return updated proposal + FillReport.

        The trade_proposal entry/stop/target prices are adjusted by slippage
        BEFORE R:R is recalculated, ensuring realistic risk/reward ratios.

        Returns
        -------
        (updated_proposal, fill_report)
        """
        if not trade_proposal.get("proceed", False):
            return trade_proposal, None  # type: ignore[return-value]

        direction = trade_proposal.get("direction", "long")
        entry = float(trade_proposal.get("entry", 0.0))
        kelly = float(trade_proposal.get("kelly_size", 0.01))
        qty = max(1, int(portfolio_value * kelly / entry)) if entry > 0 else 1

        mode = execution_mode or self._default_mode.value
        report = self.execute(ticker, direction, qty, entry, mode, **slip_kwargs)

        # Adjust entry to actual fill price
        adjusted_entry = report.fill_price
        stop = float(trade_proposal.get("stop", 0.0))
        target1 = float(trade_proposal.get("target1", 0.0))

        if direction == "long":
            risk = adjusted_entry - stop
            reward = target1 - adjusted_entry
        else:
            risk = stop - adjusted_entry
            reward = adjusted_entry - target1

        rr = round(reward / risk, 3) if risk > 0 else 0.0

        updated = dict(trade_proposal)
        updated["entry"] = round(adjusted_entry, 4)
        updated["risk_per_share"] = round(risk, 4)
        updated["reward_per_share"] = round(reward, 4)
        updated["risk_reward_ratio"] = rr
        updated["execution_mode"] = mode
        updated["fill_report"] = {
            "fill_price": report.fill_price,
            "estimated_slippage": report.estimated_slippage,
            "actual_slippage": report.actual_slippage,
            "commission_cost": report.commission_cost,
            "slippage_bps": report.slippage_bps,
            "total_cost": report.total_cost,
        }
        return updated, report
