"""Unit tests for src/apex/execution/executor.py."""
import pytest

from src.apex.execution.executor import PaperExecutor, ExecutionMode, FillReport
from src.apex.execution.slippage_model import FixedBpsSlippage


class TestFillReport:
    def _make_report(self, **kw):
        defaults = dict(
            ticker="AAPL",
            direction="long",
            quantity=100,
            order_price=100.0,
            fill_price=100.1,
            estimated_slippage=1.0,
            actual_slippage=10.0,
            commission_cost=0.5,
            execution_mode=ExecutionMode.MARKET,
            slippage_bps=10.0,
        )
        defaults.update(kw)
        return FillReport(**defaults)

    def test_total_cost(self):
        r = self._make_report(actual_slippage=5.0, commission_cost=2.0)
        assert r.total_cost == 7.0

    def test_net_price_impact_bps(self):
        r = self._make_report(
            order_price=100.0, quantity=100,
            actual_slippage=5.0, commission_cost=5.0,
        )
        # (5+5) / (100*100) * 10000 = 10 bps
        assert abs(r.net_price_impact_bps - 10.0) < 1e-6

    def test_zero_notional_safe(self):
        r = self._make_report(order_price=0.0, quantity=0)
        assert r.net_price_impact_bps == 0.0


class TestPaperExecutor:
    def _executor(self, bps=5.0):
        return PaperExecutor(
            slippage_model=FixedBpsSlippage(bps=bps),
            commission_per_share=0.005,
            default_mode=ExecutionMode.MARKET,
        )

    def test_market_fill_long(self):
        ex = self._executor(bps=10.0)
        report = ex.execute("AAPL", "long", 100, 100.0, mode="market")
        assert report.fill_price > 100.0
        assert report.direction == "long"
        assert report.execution_mode == ExecutionMode.MARKET

    def test_market_fill_short(self):
        ex = self._executor(bps=10.0)
        report = ex.execute("AAPL", "short", 100, 100.0, mode="market")
        assert report.fill_price < 100.0

    def test_commission_calculated(self):
        ex = PaperExecutor(
            slippage_model=FixedBpsSlippage(bps=0.0),
            commission_per_share=0.01,
        )
        report = ex.execute("AAPL", "long", 200, 100.0)
        assert abs(report.commission_cost - 2.0) < 1e-6

    def test_vwap_mode_returns_report(self):
        ex = self._executor()
        report = ex.execute("AAPL", "long", 100, 100.0, mode="vwap")
        assert report.execution_mode == ExecutionMode.VWAP
        assert report.fill_price > 0

    def test_twap_mode_returns_report(self):
        ex = self._executor()
        report = ex.execute("AAPL", "long", 100, 100.0, mode="twap")
        assert report.execution_mode == ExecutionMode.TWAP
        assert report.fill_price > 0

    def test_twap_between_order_and_market_fill(self):
        """TWAP should fill between order_price and full market slippage."""
        ex = self._executor(bps=20.0)
        mkt = ex.execute("AAPL", "long", 100, 100.0, mode="market")
        twap = ex.execute("AAPL", "long", 100, 100.0, mode="twap")
        # TWAP fill should be between 100 and market fill
        assert 100.0 < twap.fill_price <= mkt.fill_price

    def test_integrate_with_trade_proposal_adjusts_entry(self):
        ex = self._executor(bps=10.0)
        proposal = {
            "proceed": True,
            "direction": "long",
            "entry": 100.0,
            "stop": 98.0,
            "target1": 104.0,
            "kelly_size": 0.01,
        }
        updated, report = ex.integrate_with_trade_proposal(
            proposal, ticker="AAPL", portfolio_value=100_000.0
        )
        assert updated["entry"] > 100.0  # slippage applied
        assert report is not None
        assert "fill_report" in updated

    def test_integrate_skips_blocked_proposal(self):
        ex = self._executor()
        proposal = {"proceed": False, "direction": "none"}
        updated, report = ex.integrate_with_trade_proposal(
            proposal, ticker="AAPL", portfolio_value=100_000.0
        )
        assert report is None
        assert updated == proposal
