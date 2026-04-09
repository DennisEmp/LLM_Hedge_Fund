"""Slippage models for the APEX execution layer.

Three models are provided:
1. FixedBpsSlippage  — constant slippage in basis points
2. AlmgrenChrissSlippage — square-root market impact:  σ * sqrt(Q / ADV) * sign
3. BidAskSpreadSlippage — half-spread slippage

All models implement ``estimate(price, quantity, side, **kwargs) -> float``
returning the estimated slippage cost in dollars (always positive).
"""
from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class SlippageSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass
class SlippageEstimate:
    model_name: str
    price: float
    quantity: int
    side: SlippageSide
    slippage_bps: float          # basis points
    slippage_dollars: float      # dollar impact
    fill_price: float            # adjusted fill price after slippage
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Model 1: Fixed BPS
# ---------------------------------------------------------------------------

class FixedBpsSlippage:
    """Constant slippage cost expressed in basis points.

    Parameters
    ----------
    bps : float
        One-way slippage in basis points (e.g. 5 = 0.05 %).
    """

    name = "fixed_bps"

    def __init__(self, bps: float = 5.0) -> None:
        self.bps = bps

    def estimate(
        self,
        price: float,
        quantity: int,
        side: SlippageSide | str = SlippageSide.BUY,
        **_kwargs,
    ) -> SlippageEstimate:
        side = SlippageSide(side)
        slippage_dollars = price * abs(quantity) * (self.bps / 10_000.0)
        slippage_bps = self.bps

        if side == SlippageSide.BUY:
            fill_price = price * (1 + self.bps / 10_000.0)
        else:
            fill_price = price * (1 - self.bps / 10_000.0)

        return SlippageEstimate(
            model_name=self.name,
            price=price,
            quantity=quantity,
            side=side,
            slippage_bps=slippage_bps,
            slippage_dollars=slippage_dollars,
            fill_price=fill_price,
        )


# ---------------------------------------------------------------------------
# Model 2: Almgren-Chriss square-root market impact
# ---------------------------------------------------------------------------

class AlmgrenChrissSlippage:
    """Square-root market impact model:  σ * sqrt(Q / ADV) * sign(side).

    Parameters
    ----------
    volatility : float
        Daily return volatility of the asset (σ), as a fraction (e.g. 0.02 = 2 %).
    adv : float
        Average daily trading volume in shares (ADV).
    eta : float
        Temporary market impact coefficient (default 0.1).
    """

    name = "almgren_chriss"

    def __init__(
        self,
        volatility: float = 0.02,
        adv: float = 1_000_000.0,
        eta: float = 0.1,
    ) -> None:
        self.volatility = volatility
        self.adv = adv
        self.eta = eta

    def estimate(
        self,
        price: float,
        quantity: int,
        side: SlippageSide | str = SlippageSide.BUY,
        volatility: Optional[float] = None,
        adv: Optional[float] = None,
        **_kwargs,
    ) -> SlippageEstimate:
        side = SlippageSide(side)
        vol = volatility if volatility is not None else self.volatility
        adv_val = adv if adv is not None else self.adv

        qty = abs(quantity)
        # σ * sqrt(Q / ADV) — market impact fraction
        impact_fraction = self.eta * vol * math.sqrt(qty / max(adv_val, 1.0))
        slippage_bps = impact_fraction * 10_000.0
        slippage_dollars = price * qty * impact_fraction

        if side == SlippageSide.BUY:
            fill_price = price * (1.0 + impact_fraction)
        else:
            fill_price = price * (1.0 - impact_fraction)

        return SlippageEstimate(
            model_name=self.name,
            price=price,
            quantity=quantity,
            side=side,
            slippage_bps=slippage_bps,
            slippage_dollars=slippage_dollars,
            fill_price=fill_price,
        )


# ---------------------------------------------------------------------------
# Model 3: Bid-Ask Spread
# ---------------------------------------------------------------------------

class BidAskSpreadSlippage:
    """Half-spread slippage model.

    Assumes the trader always crosses the spread (market order).
    Slippage = half_spread_bps for each leg.

    Parameters
    ----------
    spread_bps : float
        Full bid-ask spread in basis points (e.g. 10 bps → half = 5 bps per side).
    """

    name = "bid_ask_spread"

    def __init__(self, spread_bps: float = 10.0) -> None:
        self.spread_bps = spread_bps

    def estimate(
        self,
        price: float,
        quantity: int,
        side: SlippageSide | str = SlippageSide.BUY,
        spread_bps: Optional[float] = None,
        **_kwargs,
    ) -> SlippageEstimate:
        side = SlippageSide(side)
        bps = (spread_bps if spread_bps is not None else self.spread_bps) / 2.0
        slippage_dollars = price * abs(quantity) * (bps / 10_000.0)

        if side == SlippageSide.BUY:
            fill_price = price * (1.0 + bps / 10_000.0)
        else:
            fill_price = price * (1.0 - bps / 10_000.0)

        return SlippageEstimate(
            model_name=self.name,
            price=price,
            quantity=quantity,
            side=side,
            slippage_bps=bps,
            slippage_dollars=slippage_dollars,
            fill_price=fill_price,
        )


# ---------------------------------------------------------------------------
# Default composite estimator
# ---------------------------------------------------------------------------

class CompositeSlippage:
    """Combines all three models and returns a weighted average."""

    name = "composite"

    def __init__(
        self,
        fixed_bps: float = 3.0,
        spread_bps: float = 8.0,
        volatility: float = 0.02,
        adv: float = 1_000_000.0,
        weights: tuple[float, float, float] = (0.3, 0.4, 0.3),
    ) -> None:
        self._fixed = FixedBpsSlippage(bps=fixed_bps)
        self._ac = AlmgrenChrissSlippage(volatility=volatility, adv=adv)
        self._spread = BidAskSpreadSlippage(spread_bps=spread_bps)
        self._w = weights

    def estimate(
        self,
        price: float,
        quantity: int,
        side: SlippageSide | str = SlippageSide.BUY,
        **kwargs,
    ) -> SlippageEstimate:
        side = SlippageSide(side)
        e1 = self._fixed.estimate(price, quantity, side, **kwargs)
        e2 = self._ac.estimate(price, quantity, side, **kwargs)
        e3 = self._spread.estimate(price, quantity, side, **kwargs)

        w1, w2, w3 = self._w
        total = w1 + w2 + w3
        bps = (w1 * e1.slippage_bps + w2 * e2.slippage_bps + w3 * e3.slippage_bps) / total
        dollars = (
            w1 * e1.slippage_dollars + w2 * e2.slippage_dollars + w3 * e3.slippage_dollars
        ) / total

        if side == SlippageSide.BUY:
            fill_price = price * (1.0 + bps / 10_000.0)
        else:
            fill_price = price * (1.0 - bps / 10_000.0)

        return SlippageEstimate(
            model_name=self.name,
            price=price,
            quantity=quantity,
            side=side,
            slippage_bps=bps,
            slippage_dollars=dollars,
            fill_price=fill_price,
        )
