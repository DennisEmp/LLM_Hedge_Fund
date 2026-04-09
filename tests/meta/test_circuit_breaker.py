"""Unit tests for src/meta/circuit_breaker.py."""
import pytest

from src.meta.circuit_breaker import CircuitBreaker, BreakerLevel


@pytest.fixture()
def cb():
    return CircuitBreaker(db=None, initial_value=100_000.0)


class TestCircuitBreakerLevels:
    def test_initial_state_clear(self, cb):
        status = cb.status()
        assert status.level == BreakerLevel.CLEAR
        assert status.new_trades_allowed is True
        assert status.size_multiplier == 1.0

    def test_yellow_triggered_at_5pct_drawdown(self, cb):
        status = cb.update(current_value=94_999.0)  # > 5% drawdown
        assert status.level == BreakerLevel.YELLOW
        assert status.size_multiplier == 0.5
        assert status.new_trades_allowed is True

    def test_yellow_not_triggered_below_threshold(self, cb):
        status = cb.update(current_value=95_500.0)  # < 5% drawdown
        assert status.level == BreakerLevel.CLEAR

    def test_orange_triggered_at_10pct_drawdown(self, cb):
        status = cb.update(current_value=89_000.0)
        assert status.level == BreakerLevel.ORANGE
        assert status.size_multiplier == 0.0
        assert status.new_trades_allowed is False

    def test_red_triggered_at_15pct_drawdown(self, cb):
        status = cb.update(current_value=84_000.0)
        assert status.level == BreakerLevel.RED
        assert status.size_multiplier == 0.0
        assert status.new_trades_allowed is False
        assert status.manual_unlock_required is True

    def test_red_triggered_by_daily_loss(self, cb):
        # Simulate 3.1% daily loss
        status = cb.update(current_value=98_000.0, day_open_value=101_341.0)
        # daily loss > 3%
        assert status.level == BreakerLevel.RED

    def test_red_requires_manual_unlock(self, cb):
        cb.update(current_value=84_000.0)  # triggers red
        assert cb.is_trade_blocked() is True
        # Even with recovery, remains locked until manual reset
        cb.update(current_value=100_000.0)
        assert cb._manual_lock is True

    def test_manual_reset_clears_red(self, cb):
        cb.update(current_value=80_000.0)
        assert cb._level == BreakerLevel.RED
        cb.reset_manual(reason="operator cleared")
        assert cb._level == BreakerLevel.CLEAR
        assert cb._manual_lock is False

    def test_regime_override_on_red(self, cb):
        cb.update(current_value=80_000.0)
        assert cb.regime_override() == "Crisis"

    def test_no_regime_override_on_yellow(self, cb):
        cb.update(current_value=94_000.0)
        assert cb.regime_override() is None

    def test_peak_updates_on_recovery(self, cb):
        cb.update(current_value=110_000.0)  # new high
        assert cb._peak == 110_000.0

    def test_drawdown_calculated_from_peak(self, cb):
        cb.update(current_value=110_000.0)  # peak = 110k
        status = cb.update(current_value=98_900.0)  # ~10.1% drawdown from 110k
        assert status.level == BreakerLevel.ORANGE


class TestCircuitBreakerStatusMessage:
    def test_clear_message(self, cb):
        s = cb.status()
        assert "normal" in s.message.lower()

    def test_yellow_message_contains_drawdown(self, cb):
        cb.update(current_value=94_000.0)
        s = cb.status()
        assert "yellow" in s.message.lower()

    def test_red_message_warns(self, cb):
        cb.update(current_value=80_000.0)
        s = cb.status()
        assert "red" in s.message.lower() or "manual" in s.message.lower()
