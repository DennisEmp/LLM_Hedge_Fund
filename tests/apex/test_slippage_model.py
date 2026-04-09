"""Unit tests for src/apex/execution/slippage_model.py."""
import math
import pytest

from src.apex.execution.slippage_model import (
    FixedBpsSlippage,
    AlmgrenChrissSlippage,
    BidAskSpreadSlippage,
    CompositeSlippage,
    SlippageSide,
    SlippageEstimate,
)


# ---------------------------------------------------------------------------
# FixedBpsSlippage
# ---------------------------------------------------------------------------

class TestFixedBpsSlippage:
    def test_buy_fill_price_higher(self):
        model = FixedBpsSlippage(bps=10.0)
        est = model.estimate(price=100.0, quantity=100, side=SlippageSide.BUY)
        assert est.fill_price > 100.0
        assert abs(est.fill_price - 100.1) < 1e-6

    def test_sell_fill_price_lower(self):
        model = FixedBpsSlippage(bps=10.0)
        est = model.estimate(price=100.0, quantity=100, side=SlippageSide.SELL)
        assert est.fill_price < 100.0

    def test_slippage_dollars(self):
        model = FixedBpsSlippage(bps=5.0)
        est = model.estimate(price=200.0, quantity=50, side=SlippageSide.BUY)
        expected = 200.0 * 50 * (5.0 / 10_000.0)
        assert abs(est.slippage_dollars - expected) < 1e-6

    def test_slippage_bps_matches(self):
        model = FixedBpsSlippage(bps=7.0)
        est = model.estimate(100.0, 1, SlippageSide.BUY)
        assert est.slippage_bps == 7.0

    def test_model_name(self):
        assert FixedBpsSlippage.name == "fixed_bps"

    def test_string_side_accepted(self):
        model = FixedBpsSlippage(bps=5.0)
        est = model.estimate(100.0, 10, side="buy")
        assert est.side == SlippageSide.BUY


# ---------------------------------------------------------------------------
# AlmgrenChrissSlippage
# ---------------------------------------------------------------------------

class TestAlmgrenChrissSlippage:
    def test_zero_quantity_minimal_impact(self):
        model = AlmgrenChrissSlippage(volatility=0.02, adv=1_000_000.0)
        est = model.estimate(price=100.0, quantity=1, side=SlippageSide.BUY)
        assert est.slippage_bps >= 0

    def test_larger_qty_higher_impact(self):
        model = AlmgrenChrissSlippage(volatility=0.02, adv=1_000_000.0)
        small = model.estimate(100.0, 100, SlippageSide.BUY)
        large = model.estimate(100.0, 10_000, SlippageSide.BUY)
        assert large.slippage_bps > small.slippage_bps

    def test_market_impact_formula(self):
        """σ * sqrt(Q/ADV) * eta should match manually."""
        sigma, adv, eta, qty = 0.02, 1_000_000.0, 0.1, 10_000
        model = AlmgrenChrissSlippage(volatility=sigma, adv=adv, eta=eta)
        est = model.estimate(100.0, qty, SlippageSide.BUY)
        expected_frac = eta * sigma * math.sqrt(qty / adv)
        assert abs(est.slippage_bps - expected_frac * 10_000.0) < 1e-4

    def test_sell_fill_below_price(self):
        model = AlmgrenChrissSlippage()
        est = model.estimate(100.0, 1000, SlippageSide.SELL)
        assert est.fill_price < 100.0

    def test_override_adv_via_kwarg(self):
        model = AlmgrenChrissSlippage(adv=1_000_000.0)
        est_default = model.estimate(100.0, 5000, SlippageSide.BUY)
        est_small_adv = model.estimate(100.0, 5000, SlippageSide.BUY, adv=10_000.0)
        assert est_small_adv.slippage_bps > est_default.slippage_bps


# ---------------------------------------------------------------------------
# BidAskSpreadSlippage
# ---------------------------------------------------------------------------

class TestBidAskSpreadSlippage:
    def test_half_spread_applied(self):
        model = BidAskSpreadSlippage(spread_bps=20.0)
        est = model.estimate(100.0, 100, SlippageSide.BUY)
        # half spread = 10 bps
        assert abs(est.slippage_bps - 10.0) < 1e-6

    def test_buy_fill_above_price(self):
        model = BidAskSpreadSlippage(spread_bps=10.0)
        est = model.estimate(100.0, 100, SlippageSide.BUY)
        assert est.fill_price > 100.0

    def test_sell_fill_below_price(self):
        model = BidAskSpreadSlippage(spread_bps=10.0)
        est = model.estimate(100.0, 100, SlippageSide.SELL)
        assert est.fill_price < 100.0

    def test_override_spread_via_kwarg(self):
        model = BidAskSpreadSlippage(spread_bps=10.0)
        est = model.estimate(100.0, 100, SlippageSide.BUY, spread_bps=20.0)
        assert abs(est.slippage_bps - 10.0) < 1e-6  # half of 20


# ---------------------------------------------------------------------------
# CompositeSlippage
# ---------------------------------------------------------------------------

class TestCompositeSlippage:
    def test_returns_slippage_estimate(self):
        model = CompositeSlippage()
        est = model.estimate(100.0, 500, SlippageSide.BUY)
        assert isinstance(est, SlippageEstimate)
        assert est.slippage_bps > 0

    def test_buy_and_sell_symmetric(self):
        model = CompositeSlippage()
        buy = model.estimate(100.0, 500, SlippageSide.BUY)
        sell = model.estimate(100.0, 500, SlippageSide.SELL)
        # Fill prices should be on opposite sides of mid
        assert buy.fill_price > 100.0
        assert sell.fill_price < 100.0
