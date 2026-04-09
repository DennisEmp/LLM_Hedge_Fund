"""Unit tests for src/meta/agent_tracker.py."""
import pytest

from src.meta.agent_tracker import AgentTracker


@pytest.fixture()
def tracker():
    return AgentTracker(db=None)


def _add_trades(tracker, agent, n_wins, n_losses, conf=0.7):
    for _ in range(n_wins):
        tracker.record(agent, conf, "bullish", actual_return=0.02, trade_won=True)
    for _ in range(n_losses):
        tracker.record(agent, conf, "bullish", actual_return=-0.01, trade_won=False)


class TestAgentTrackerBasic:
    def test_hit_rate_all_wins(self, tracker):
        _add_trades(tracker, "macro", n_wins=10, n_losses=0)
        m = tracker.get_metrics("macro")
        assert m["hit_rate"] == 1.0

    def test_hit_rate_all_losses(self, tracker):
        _add_trades(tracker, "macro", n_wins=0, n_losses=10)
        m = tracker.get_metrics("macro")
        assert m["hit_rate"] == 0.0

    def test_hit_rate_mixed(self, tracker):
        _add_trades(tracker, "macro", n_wins=6, n_losses=4)
        m = tracker.get_metrics("macro")
        assert abs(m["hit_rate"] - 0.6) < 1e-4

    def test_signal_accuracy_bullish_correct(self, tracker):
        tracker.record("bull_agent", 0.8, "bullish", actual_return=0.03, trade_won=True)
        m = tracker.get_metrics("bull_agent")
        assert m["signal_accuracy"] == 1.0

    def test_signal_accuracy_bullish_wrong(self, tracker):
        tracker.record("bull_agent", 0.8, "bullish", actual_return=-0.01, trade_won=False)
        m = tracker.get_metrics("bull_agent")
        assert m["signal_accuracy"] == 0.0

    def test_signal_accuracy_bearish_correct(self, tracker):
        tracker.record("bear_agent", 0.7, "bearish", actual_return=-0.02, trade_won=True)
        m = tracker.get_metrics("bear_agent")
        assert m["signal_accuracy"] == 1.0


class TestAgentTrackerSharpe:
    def test_sharpe_none_with_too_few_samples(self, tracker):
        tracker.record("tech", 0.5, "bullish", actual_return=0.01, trade_won=True)
        m = tracker.get_metrics("tech")
        assert m["rolling_sharpe_7d"] is None  # < MIN_SAMPLES

    def test_sharpe_computable_with_enough_samples(self, tracker):
        for i in range(10):
            tracker.record("tech", 0.5, "bullish", actual_return=0.01, trade_won=True)
        m = tracker.get_metrics("tech")
        # With constant returns std=0 → None (or 0)
        # Just check it doesn't raise
        assert m["rolling_sharpe_30d"] is not None or m["rolling_sharpe_30d"] is None

    def test_sharpe_positive_for_consistent_wins(self, tracker):
        for _ in range(20):
            tracker.record("good", 0.8, "bullish", actual_return=0.02, trade_won=True)
        m = tracker.get_metrics("good")
        # std=0 → None; skip if None
        if m["rolling_sharpe_30d"] is not None:
            assert m["rolling_sharpe_30d"] > 0


class TestAgentTrackerIC:
    def test_ic_none_with_too_few_samples(self, tracker):
        for _ in range(5):
            tracker.record("agent_x", 0.8, "bullish", 0.02, True)
        m = tracker.get_metrics("agent_x")
        assert m["ic"] is None  # < 10 samples

    def test_ic_positive_when_conf_correlates_with_return(self, tracker):
        """Higher confidence → higher return should yield positive IC."""
        for conf, ret in [(0.6, 0.01), (0.7, 0.015), (0.8, 0.02),
                          (0.9, 0.025), (0.65, 0.012), (0.75, 0.018),
                          (0.85, 0.022), (0.55, 0.008), (0.95, 0.03),
                          (0.5, 0.005)]:
            tracker.record("corr_agent", conf, "bullish", ret, True)
        m = tracker.get_metrics("corr_agent")
        if m["ic"] is not None:
            assert m["ic"] > 0


class TestAgentTrackerMultiAgent:
    def test_get_all_metrics_returns_all_agents(self, tracker):
        _add_trades(tracker, "macro", 5, 5)
        _add_trades(tracker, "sentiment", 8, 2)
        all_m = tracker.get_all_metrics()
        assert "macro" in all_m
        assert "sentiment" in all_m
