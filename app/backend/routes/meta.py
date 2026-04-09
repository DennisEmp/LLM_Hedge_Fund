"""Meta-governance API endpoints.

GET /meta/agent-health      — per-agent rolling metrics (IC, Sharpe, hit_rate)
GET /meta/system-health     — circuit breaker status + overall system health
GET /meta/governance-events — recent GovernanceEvent log
GET /apex/circuit-breaker/status — circuit breaker status (alias for apex namespace)
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.backend.database.connection import get_db

router = APIRouter(prefix="/meta")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Agent Health
# ---------------------------------------------------------------------------

@router.get("/agent-health")
def get_agent_health(
    agent_name: Optional[str] = Query(None, description="Filter by agent name"),
    limit: int = Query(20, ge=1, le=200),
    db: Session = Depends(get_db),
):
    """Return per-agent rolling performance metrics."""
    try:
        from app.backend.database.models import AgentPerformanceRecord

        q = db.query(AgentPerformanceRecord).order_by(
            AgentPerformanceRecord.created_at.desc()
        )
        if agent_name:
            q = q.filter(AgentPerformanceRecord.agent_name == agent_name)

        rows = q.limit(limit).all()

        return {
            "agents": [
                {
                    "agent_name": r.agent_name,
                    "signal_accuracy": r.signal_accuracy,
                    "rolling_sharpe_7d": r.rolling_sharpe_7d,
                    "rolling_sharpe_30d": r.rolling_sharpe_30d,
                    "ic": r.ic,
                    "hit_rate": r.hit_rate,
                    "trade_count": r.trade_count,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in rows
            ],
            "count": len(rows),
        }
    except Exception as exc:
        logger.error("get_agent_health failed: %s", exc)
        return {"agents": [], "count": 0, "error": str(exc)}


# ---------------------------------------------------------------------------
# System Health (circuit breaker + summary)
# ---------------------------------------------------------------------------

@router.get("/system-health")
def get_system_health(db: Session = Depends(get_db)):
    """Return circuit breaker status + recent kill-switch events."""
    try:
        from app.backend.database.models import GovernanceEvent, ApexGlobalRegime

        # Latest circuit breaker event
        latest_cb = (
            db.query(GovernanceEvent)
            .filter(GovernanceEvent.agent_name == "SYSTEM")
            .order_by(GovernanceEvent.created_at.desc())
            .first()
        )

        # Latest regime
        latest_regime = (
            db.query(ApexGlobalRegime)
            .order_by(ApexGlobalRegime.created_at.desc())
            .first()
        )

        # Kill events in last 7 days
        from datetime import datetime, timezone, timedelta

        week_ago = datetime.now(timezone.utc) - timedelta(days=7)
        recent_kills = (
            db.query(GovernanceEvent)
            .filter(
                GovernanceEvent.agent_name != "SYSTEM",
                GovernanceEvent.created_at >= week_ago,
            )
            .order_by(GovernanceEvent.created_at.desc())
            .limit(10)
            .all()
        )

        return {
            "circuit_breaker": {
                "action": latest_cb.action if latest_cb else "clear",
                "reason": latest_cb.reason if latest_cb else None,
                "new_weight": latest_cb.new_weight if latest_cb else 1.0,
                "timestamp": latest_cb.created_at.isoformat() if latest_cb and latest_cb.created_at else None,
            },
            "regime": latest_regime.trend_regime if latest_regime else "unknown",
            "recent_kill_events": [
                {
                    "agent_name": e.agent_name,
                    "action": e.action,
                    "reason": e.reason,
                    "old_weight": e.old_weight,
                    "new_weight": e.new_weight,
                    "timestamp": e.created_at.isoformat() if e.created_at else None,
                }
                for e in recent_kills
            ],
        }
    except Exception as exc:
        logger.error("get_system_health failed: %s", exc)
        return {"circuit_breaker": {}, "regime": "unknown", "error": str(exc)}


# ---------------------------------------------------------------------------
# Governance Events log
# ---------------------------------------------------------------------------

@router.get("/governance-events")
def get_governance_events(
    agent_name: Optional[str] = Query(None),
    action: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
    db: Session = Depends(get_db),
):
    """Return recent governance events (kill-switch + circuit breaker actions)."""
    try:
        from app.backend.database.models import GovernanceEvent

        q = db.query(GovernanceEvent).order_by(GovernanceEvent.created_at.desc())
        if agent_name:
            q = q.filter(GovernanceEvent.agent_name == agent_name)
        if action:
            q = q.filter(GovernanceEvent.action == action)
        rows = q.limit(limit).all()

        return {
            "events": [
                {
                    "id": r.id,
                    "agent_name": r.agent_name,
                    "action": r.action,
                    "reason": r.reason,
                    "old_weight": r.old_weight,
                    "new_weight": r.new_weight,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in rows
            ],
            "count": len(rows),
        }
    except Exception as exc:
        logger.error("get_governance_events failed: %s", exc)
        return {"events": [], "count": 0, "error": str(exc)}


# ---------------------------------------------------------------------------
# Circuit breaker status — also registered under /apex namespace
# ---------------------------------------------------------------------------

circuit_breaker_router = APIRouter(prefix="/apex")


@circuit_breaker_router.get("/circuit-breaker/status")
def get_circuit_breaker_status(db: Session = Depends(get_db)):
    """Return the latest circuit breaker status."""
    try:
        from app.backend.database.models import GovernanceEvent

        latest = (
            db.query(GovernanceEvent)
            .filter(GovernanceEvent.agent_name == "SYSTEM")
            .order_by(GovernanceEvent.created_at.desc())
            .first()
        )

        if not latest:
            return {
                "level": "clear",
                "message": "No circuit breaker events recorded",
                "new_trades_allowed": True,
                "size_multiplier": 1.0,
            }

        action = latest.action or ""
        level = action.replace("circuit_breaker_", "") if action.startswith("circuit_breaker_") else "unknown"
        new_trades_allowed = level not in ("orange", "red")
        size_multiplier = 0.5 if level == "yellow" else (0.0 if level in ("orange", "red") else 1.0)

        return {
            "level": level,
            "reason": latest.reason,
            "new_trades_allowed": new_trades_allowed,
            "size_multiplier": size_multiplier,
            "timestamp": latest.created_at.isoformat() if latest.created_at else None,
        }
    except Exception as exc:
        logger.error("get_circuit_breaker_status failed: %s", exc)
        return {"level": "unknown", "error": str(exc)}
