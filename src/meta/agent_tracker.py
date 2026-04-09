"""Agent Performance Tracker — per-agent rolling metrics.

Tracks for every analyst agent:
  - signal_accuracy    : fraction of signals that matched actual direction
  - rolling_sharpe_7d  : annualised Sharpe of agent-attributed PnL, 7-day window
  - rolling_sharpe_30d : same, 30-day window
  - IC (Information Coefficient) : Pearson correlation of stated confidence with actual return
  - hit_rate           : fraction of closed trades that were profitable

All metrics are persisted in the AgentPerformanceRecord table.
"""
from __future__ import annotations

import logging
import math
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

_ANNUALISE = math.sqrt(252)
_MIN_SAMPLES_SHARPE = 5
_MIN_SAMPLES_IC = 10


class AgentTracker:
    """Per-agent rolling performance tracker.

    Parameters
    ----------
    db : SQLAlchemy session or None (in-memory mode)
    window_7 : int  — short-window size in trades (default 30)
    window_30 : int — long-window size in trades (default 120)
    """

    def __init__(
        self,
        db=None,
        window_7: int = 30,
        window_30: int = 120,
    ) -> None:
        self._db = db
        self._w7 = window_7
        self._w30 = window_30

        # Per-agent buffers: deque of (confidence, realized_return)
        self._returns: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=window_30)
        )
        self._returns_7: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=window_7)
        )
        self._ic_buf: dict[str, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=window_30)
        )
        self._win_buf: dict[str, deque[bool]] = defaultdict(
            lambda: deque(maxlen=window_30)
        )
        self._signal_acc_buf: dict[str, deque[bool]] = defaultdict(
            lambda: deque(maxlen=window_30)
        )

    # ------------------------------------------------------------------
    # Public API — record a signal + outcome
    # ------------------------------------------------------------------

    def record(
        self,
        agent_name: str,
        stated_confidence: float,    # 0.0 – 1.0
        signal_direction: str,       # "bullish" | "bearish" | "neutral"
        actual_return: float,        # signed return: positive if trade was profitable
        trade_won: bool,
    ) -> dict:
        """Record a closed trade outcome for an agent.

        Parameters
        ----------
        agent_name : str
        stated_confidence : float — agent's stated probability (0-1)
        signal_direction : "bullish" | "bearish" | "neutral"
        actual_return : float — signed P&L return of the trade (0.02 = +2%)
        trade_won : bool

        Returns
        -------
        dict with all current metrics for this agent
        """
        # Signal accuracy: bullish → positive return is correct
        if signal_direction == "bullish":
            correct = actual_return > 0
        elif signal_direction == "bearish":
            correct = actual_return < 0
        else:
            correct = abs(actual_return) < 0.005  # neutral is "right" if flat

        self._signal_acc_buf[agent_name].append(correct)
        self._returns[agent_name].append(actual_return)
        self._returns_7[agent_name].append(actual_return)
        self._ic_buf[agent_name].append((stated_confidence, actual_return))
        self._win_buf[agent_name].append(trade_won)

        metrics = self.get_metrics(agent_name)
        self._persist(agent_name, metrics)
        return metrics

    def get_metrics(self, agent_name: str) -> dict:
        return {
            "agent_name": agent_name,
            "signal_accuracy": self._signal_accuracy(agent_name),
            "rolling_sharpe_7d": self._rolling_sharpe(self._returns_7[agent_name]),
            "rolling_sharpe_30d": self._rolling_sharpe(self._returns[agent_name]),
            "ic": self._information_coefficient(agent_name),
            "hit_rate": self._hit_rate(agent_name),
            "trade_count": len(self._returns[agent_name]),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def get_all_metrics(self) -> dict[str, dict]:
        return {name: self.get_metrics(name) for name in self._returns}

    # ------------------------------------------------------------------
    # Metric calculations
    # ------------------------------------------------------------------

    def _signal_accuracy(self, name: str) -> Optional[float]:
        buf = self._signal_acc_buf[name]
        if not buf:
            return None
        return round(sum(buf) / len(buf), 4)

    def _rolling_sharpe(self, buf: deque) -> Optional[float]:
        if len(buf) < _MIN_SAMPLES_SHARPE:
            return None
        rets = list(buf)
        n = len(rets)
        mean = sum(rets) / n
        variance = sum((r - mean) ** 2 for r in rets) / (n - 1)
        std = math.sqrt(variance)
        if std < 1e-12:
            return None
        return round(_ANNUALISE * mean / std, 4)

    def _information_coefficient(self, name: str) -> Optional[float]:
        buf = self._ic_buf[name]
        if len(buf) < _MIN_SAMPLES_IC:
            return None
        confs = [x[0] for x in buf]
        rets  = [x[1] for x in buf]
        n = len(confs)
        mean_c = sum(confs) / n
        mean_r = sum(rets) / n
        cov = sum((c - mean_c) * (r - mean_r) for c, r in zip(confs, rets)) / (n - 1)
        std_c = math.sqrt(sum((c - mean_c) ** 2 for c in confs) / (n - 1))
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rets) / (n - 1))
        if std_c < 1e-12 or std_r < 1e-12:
            return None
        return round(cov / (std_c * std_r), 4)

    def _hit_rate(self, name: str) -> Optional[float]:
        buf = self._win_buf[name]
        if not buf:
            return None
        return round(sum(buf) / len(buf), 4)

    # ------------------------------------------------------------------
    # DB persistence
    # ------------------------------------------------------------------

    def _persist(self, agent_name: str, metrics: dict) -> None:
        if self._db is None:
            return
        try:
            from app.backend.database.models import AgentPerformanceRecord

            row = AgentPerformanceRecord(
                agent_name=agent_name,
                signal_accuracy=metrics["signal_accuracy"],
                rolling_sharpe_7d=metrics["rolling_sharpe_7d"],
                rolling_sharpe_30d=metrics["rolling_sharpe_30d"],
                ic=metrics["ic"],
                hit_rate=metrics["hit_rate"],
                trade_count=metrics["trade_count"],
            )
            self._db.add(row)
            self._db.commit()
        except Exception as exc:  # noqa: BLE001
            logger.warning("AgentTracker: failed to persist: %s", exc)
            if self._db:
                try:
                    self._db.rollback()
                except Exception:
                    pass
