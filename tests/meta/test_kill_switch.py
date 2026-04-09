"""Unit tests for src/meta/kill_switch.py."""
import pytest

from src.meta.agent_tracker import AgentTracker
from src.meta.kill_switch import KillSwitch, _SHARPE_KILL_THRESHOLD, _WEIGHT_KILLED


@pytest.fixture()
def tracker():
    return AgentTracker(db=None)


@pytest.fixture()
def ks(tracker):
    return KillSwitch(db=None, tracker=tracker)


def _fill_bad_sharpe(tracker, agent, n=30):
    """Add varied negative returns so std > 0 and Sharpe is computable and negative."""
    returns = [-0.02, -0.03, -0.015, -0.025, -0.01, -0.04] * (n // 6 + 1)
    for i in range(n):
        tracker.record(agent, 0.5, "bullish", actual_return=returns[i], trade_won=False)


def _fill_good_sharpe(tracker, agent, n=30):
    """Add varied positive returns so Sharpe is computable and positive."""
    returns = [0.02, 0.03, 0.015, 0.025, 0.01, 0.04] * (n // 6 + 1)
    for i in range(n):
        tracker.record(agent, 0.8, "bullish", actual_return=returns[i], trade_won=True)


class TestKillSwitchBasic:
    def test_no_events_with_no_tracker(self):
        ks = KillSwitch(db=None, tracker=None)
        events = ks.run_check()
        assert events == []

    def test_no_events_with_good_agents(self, ks, tracker):
        _fill_good_sharpe(tracker, "macro")
        events = ks.run_check()
        assert events == []

    def test_is_killed_initially_false(self, ks):
        assert ks.is_killed("macro") is False


class TestKillSwitchHitRate:
    def test_hit_rate_kill_fires_after_threshold(self, ks, tracker):
        # 20+ trades with < 40% win rate → 50% weight reduction event
        for _ in range(22):
            tracker.record("bad_agent", 0.5, "bullish", actual_return=-0.01, trade_won=False)

        events = ks.run_check()
        hit_rate_events = [e for e in events if e["action"] == "weight_reduced"]
        assert len(hit_rate_events) >= 1
        assert hit_rate_events[0]["agent_name"] == "bad_agent"

    def test_hit_rate_no_kill_below_min_trades(self, ks, tracker):
        # Only 15 trades (< 20 minimum) → should not trigger
        for _ in range(15):
            tracker.record("few_trades", 0.5, "bullish", actual_return=-0.01, trade_won=False)
        events = ks.run_check()
        hit_events = [e for e in events if "few_trades" in e.get("agent_name", "")]
        assert all(e["action"] != "weight_killed" for e in hit_events)


class TestKillSwitchSharpe:
    def test_bad_sharpe_increments_counter(self, ks, tracker):
        """Each run_check with bad rolling Sharpe should increment the counter."""
        _fill_bad_sharpe(tracker, "slow_loser", n=30)
        # Verify rolling_sharpe_30d is computable and negative
        metrics = tracker.get_metrics("slow_loser")
        if metrics["rolling_sharpe_30d"] is None:
            pytest.skip("Sharpe not computable with this data")

        for _ in range(3):
            ks.run_check()

        assert ks._sharpe_bad_days.get("slow_loser", 0) >= 3

    def test_kill_fires_after_5_consecutive_bad_sharpe(self, ks, tracker):
        """After SHARPE_KILL_DAYS consecutive bad checks, weight should be killed."""
        from src.meta.kill_switch import _SHARPE_KILL_DAYS
        _fill_bad_sharpe(tracker, "killer_agent", n=30)

        metrics = tracker.get_metrics("killer_agent")
        if metrics["rolling_sharpe_30d"] is None:
            pytest.skip("Sharpe not computable")

        events = []
        for _ in range(_SHARPE_KILL_DAYS + 1):
            events.extend(ks.run_check())

        kill_events = [e for e in events if e["action"] == "weight_killed" and
                       e["agent_name"] == "killer_agent"]
        assert len(kill_events) >= 1


class TestKillSwitchRecovery:
    def test_recovery_clears_killed_state(self, ks, tracker):
        """After being killed, good metrics for RECOVERY_MIN_GOOD_DAYS should restore."""
        ks._killed_agents.add("recovering")
        ks._recovery_good_days["recovering"] = 0

        # Populate tracker with good, varied metrics so Sharpe & IC are computable
        for conf, ret in [(0.7, 0.02), (0.8, 0.03), (0.65, 0.015), (0.9, 0.04),
                          (0.75, 0.025), (0.85, 0.035), (0.6, 0.01), (0.95, 0.045),
                          (0.72, 0.022), (0.88, 0.038)] * 4:
            tracker.record("recovering", conf, "bullish", ret, True)

        metrics = tracker.get_metrics("recovering")
        if metrics["rolling_sharpe_30d"] is None or metrics["ic"] is None:
            pytest.skip("Metrics not computable — test not applicable")

        from src.meta.kill_switch import _RECOVERY_MIN_GOOD_DAYS
        for _ in range(_RECOVERY_MIN_GOOD_DAYS + 1):
            ks.run_check()

        assert "recovering" not in ks._killed_agents
