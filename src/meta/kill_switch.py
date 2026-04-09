"""Kill Switch — automatic weight suppression for underperforming agents.

APScheduler job runs every 24 hours and checks:
  1. rolling_sharpe_30d < -0.5 for ≥ 5 consecutive days → weight → 0.01
  2. IC < -0.05 for ≥ 10 consecutive days              → weight → 0.01
  3. hit_rate < 40 % on ≥ 20 trades                   → 50 % weight reduction

Recovery: an agent regains full weight when its rolling_sharpe_30d > 0.3
AND IC > 0.0 on the next check (minimum 5 good days post-violation).

All governance actions are persisted in the GovernanceEvent table.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

# Thresholds
_SHARPE_KILL_THRESHOLD   = -0.5
_SHARPE_KILL_DAYS        = 5
_IC_KILL_THRESHOLD       = -0.05
_IC_KILL_DAYS            = 10
_HIT_RATE_KILL_THRESHOLD = 0.40
_HIT_RATE_MIN_TRADES     = 20
_HIT_RATE_REDUCTION      = 0.50   # multiply current weight by 0.5
_WEIGHT_KILLED           = 0.01   # near-zero weight for killed agents
_WEIGHT_FULL             = 1.0    # restored weight
_RECOVERY_SHARPE         = 0.3
_RECOVERY_IC             = 0.0
_RECOVERY_MIN_GOOD_DAYS  = 5


class KillSwitch:
    """Monitors agent metrics and suppresses weights on violation.

    Parameters
    ----------
    db : SQLAlchemy session or None (dry-run mode)
    tracker : AgentTracker instance (provides get_all_metrics())
    """

    def __init__(self, db=None, tracker=None) -> None:
        self._db = db
        self._tracker = tracker

        # Consecutive-bad-days counters per agent
        self._sharpe_bad_days: dict[str, int] = {}
        self._ic_bad_days: dict[str, int] = {}
        self._recovery_good_days: dict[str, int] = {}
        self._killed_agents: set[str] = set()

    # ------------------------------------------------------------------
    # APScheduler entry-point
    # ------------------------------------------------------------------

    def run_check(self) -> list[dict]:
        """Run the kill-switch check for all tracked agents.

        Returns a list of governance event dicts (may be empty).
        """
        if self._tracker is None:
            logger.warning("KillSwitch: no tracker attached — skipping check")
            return []

        events: list[dict] = []
        all_metrics = self._tracker.get_all_metrics()

        for agent_name, metrics in all_metrics.items():
            sharpe_30 = metrics.get("rolling_sharpe_30d")
            ic        = metrics.get("ic")
            hit_rate  = metrics.get("hit_rate")
            trade_cnt = metrics.get("trade_count", 0)

            current_weight = self._get_weight(agent_name)

            # ── Kill conditions ──────────────────────────────────────────
            # 1. Sharpe kill
            if sharpe_30 is not None:
                if sharpe_30 < _SHARPE_KILL_THRESHOLD:
                    self._sharpe_bad_days[agent_name] = (
                        self._sharpe_bad_days.get(agent_name, 0) + 1
                    )
                else:
                    self._sharpe_bad_days[agent_name] = 0

                if (
                    self._sharpe_bad_days.get(agent_name, 0) >= _SHARPE_KILL_DAYS
                    and current_weight > _WEIGHT_KILLED
                ):
                    ev = self._fire_event(
                        agent_name,
                        reason=f"rolling_sharpe_30d={sharpe_30:.3f} < {_SHARPE_KILL_THRESHOLD} "
                               f"for {_SHARPE_KILL_DAYS}+ days",
                        action="weight_killed",
                        old_weight=current_weight,
                        new_weight=_WEIGHT_KILLED,
                    )
                    events.append(ev)
                    self._killed_agents.add(agent_name)
                    continue  # skip further checks for this agent

            # 2. IC kill
            if ic is not None:
                if ic < _IC_KILL_THRESHOLD:
                    self._ic_bad_days[agent_name] = (
                        self._ic_bad_days.get(agent_name, 0) + 1
                    )
                else:
                    self._ic_bad_days[agent_name] = 0

                if (
                    self._ic_bad_days.get(agent_name, 0) >= _IC_KILL_DAYS
                    and current_weight > _WEIGHT_KILLED
                ):
                    ev = self._fire_event(
                        agent_name,
                        reason=f"IC={ic:.4f} < {_IC_KILL_THRESHOLD} "
                               f"for {_IC_KILL_DAYS}+ days",
                        action="weight_killed",
                        old_weight=current_weight,
                        new_weight=_WEIGHT_KILLED,
                    )
                    events.append(ev)
                    self._killed_agents.add(agent_name)
                    continue

            # 3. Hit rate reduction
            if (
                hit_rate is not None
                and trade_cnt >= _HIT_RATE_MIN_TRADES
                and hit_rate < _HIT_RATE_KILL_THRESHOLD
                and current_weight > _WEIGHT_KILLED
            ):
                new_weight = round(current_weight * _HIT_RATE_REDUCTION, 4)
                ev = self._fire_event(
                    agent_name,
                    reason=f"hit_rate={hit_rate:.2%} < {_HIT_RATE_KILL_THRESHOLD:.0%} "
                           f"on {trade_cnt} trades",
                    action="weight_reduced",
                    old_weight=current_weight,
                    new_weight=new_weight,
                )
                events.append(ev)

            # ── Recovery check ────────────────────────────────────────────
            if agent_name in self._killed_agents:
                if (
                    sharpe_30 is not None and sharpe_30 > _RECOVERY_SHARPE
                    and ic is not None and ic > _RECOVERY_IC
                ):
                    self._recovery_good_days[agent_name] = (
                        self._recovery_good_days.get(agent_name, 0) + 1
                    )
                    if self._recovery_good_days.get(agent_name, 0) >= _RECOVERY_MIN_GOOD_DAYS:
                        ev = self._fire_event(
                            agent_name,
                            reason=(
                                f"Recovery: sharpe_30d={sharpe_30:.3f} > {_RECOVERY_SHARPE}, "
                                f"IC={ic:.4f} > {_RECOVERY_IC} "
                                f"for {_RECOVERY_MIN_GOOD_DAYS}+ days"
                            ),
                            action="weight_restored",
                            old_weight=current_weight,
                            new_weight=_WEIGHT_FULL,
                        )
                        events.append(ev)
                        self._killed_agents.discard(agent_name)
                        self._recovery_good_days[agent_name] = 0
                else:
                    self._recovery_good_days[agent_name] = 0

        return events

    def is_killed(self, agent_name: str) -> bool:
        return agent_name in self._killed_agents

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_weight(self, agent_name: str) -> float:
        if self._db is None:
            return _WEIGHT_KILLED if agent_name in self._killed_agents else _WEIGHT_FULL
        try:
            from app.backend.database.models import SwarmAgentWeight

            row = (
                self._db.query(SwarmAgentWeight)
                .filter(SwarmAgentWeight.agent_name == agent_name)
                .order_by(SwarmAgentWeight.updated_at.desc())
                .first()
            )
            return float(row.weight) if row else _WEIGHT_FULL
        except Exception:
            return _WEIGHT_FULL

    def _update_weight(self, agent_name: str, new_weight: float) -> None:
        if self._db is None:
            return
        try:
            from app.backend.database.models import SwarmAgentWeight

            row = (
                self._db.query(SwarmAgentWeight)
                .filter(SwarmAgentWeight.agent_name == agent_name)
                .order_by(SwarmAgentWeight.updated_at.desc())
                .first()
            )
            if row:
                row.weight = new_weight
                row.updated_at = datetime.now(timezone.utc)
            else:
                row = SwarmAgentWeight(agent_name=agent_name, weight=new_weight)
                self._db.add(row)
            self._db.commit()
        except Exception as exc:
            logger.warning("KillSwitch: failed to update weight: %s", exc)
            if self._db:
                try:
                    self._db.rollback()
                except Exception:
                    pass

    def _fire_event(
        self,
        agent_name: str,
        reason: str,
        action: str,
        old_weight: float,
        new_weight: float,
    ) -> dict:
        logger.warning(
            "KillSwitch [%s] %s: %s → %.4f (reason: %s)",
            action, agent_name, old_weight, new_weight, reason,
        )
        self._update_weight(agent_name, new_weight)
        event = {
            "agent_name": agent_name,
            "action": action,
            "reason": reason,
            "old_weight": old_weight,
            "new_weight": new_weight,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._persist_event(event)
        return event

    def _persist_event(self, event: dict) -> None:
        if self._db is None:
            return
        try:
            from app.backend.database.models import GovernanceEvent

            row = GovernanceEvent(
                agent_name=event["agent_name"],
                action=event["action"],
                reason=event["reason"],
                old_weight=event["old_weight"],
                new_weight=event["new_weight"],
            )
            self._db.add(row)
            self._db.commit()
        except Exception as exc:  # noqa: BLE001
            logger.warning("KillSwitch: failed to persist governance event: %s", exc)
            if self._db:
                try:
                    self._db.rollback()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# APScheduler job factory
# ---------------------------------------------------------------------------

def make_kill_switch_job(db_session_factory, tracker_factory):
    """Return a callable suitable for APScheduler IntervalTrigger(hours=24).

    Usage::
        scheduler.add_job(
            make_kill_switch_job(get_db, get_tracker),
            trigger=IntervalTrigger(hours=24),
            id="kill_switch_daily",
        )
    """

    def _job():
        db = db_session_factory()
        tracker = tracker_factory()
        ks = KillSwitch(db=db, tracker=tracker)
        events = ks.run_check()
        if events:
            logger.info("KillSwitch: %d governance events fired", len(events))

    return _job
