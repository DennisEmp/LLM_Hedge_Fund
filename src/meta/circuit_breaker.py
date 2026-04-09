"""Circuit Breaker — portfolio-level drawdown protection.

Three escalation levels:
  Yellow : drawdown > 5%   → reduce position sizes by 50%
  Orange : drawdown > 10%  → stop all new trades
  Red    : drawdown > 15% OR daily loss > 3% → full block + manual unlock required

When a Red breaker is active:
  - The L0 global regime is forced to "Crisis"
  - All new trade proposals are rejected
  - Recovery requires an explicit call to ``reset_manual()``

Exposes ``GET /apex/circuit-breaker/status`` via FastAPI.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)

# Thresholds
_YELLOW_DRAWDOWN  = 0.05    # 5%
_ORANGE_DRAWDOWN  = 0.10    # 10%
_RED_DRAWDOWN     = 0.15    # 15%
_RED_DAILY_LOSS   = 0.03    # 3% daily P&L loss


class BreakerLevel(str, Enum):
    CLEAR  = "clear"
    YELLOW = "yellow"
    ORANGE = "orange"
    RED    = "red"


@dataclass
class BreakerStatus:
    level: BreakerLevel
    drawdown_pct: float
    daily_loss_pct: float
    peak_value: float
    current_value: float
    size_multiplier: float       # 1.0 = normal, 0.5 = halved, 0.0 = blocked
    new_trades_allowed: bool
    manual_unlock_required: bool
    activated_at: Optional[str]
    message: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CircuitBreaker:
    """Monitors portfolio equity curve and enforces trading limits.

    Parameters
    ----------
    db : SQLAlchemy session or None
    initial_value : float — starting portfolio value
    """

    def __init__(self, db=None, initial_value: float = 100_000.0) -> None:
        self._db = db
        self._peak: float = initial_value
        self._prev_day_value: float = initial_value
        self._level: BreakerLevel = BreakerLevel.CLEAR
        self._manual_lock: bool = False
        self._activated_at: Optional[str] = None
        self._current_value: float = initial_value

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, current_value: float, day_open_value: Optional[float] = None) -> BreakerStatus:
        """Update the circuit breaker with the latest portfolio value.

        Parameters
        ----------
        current_value : float — current total portfolio value
        day_open_value : float or None — value at start of today (for daily loss)

        Returns
        -------
        BreakerStatus
        """
        self._current_value = current_value

        # Update peak
        if current_value > self._peak:
            self._peak = current_value

        drawdown = (self._peak - current_value) / self._peak if self._peak > 0 else 0.0

        # Daily loss: only computed when caller explicitly supplies day_open_value.
        # Without it we default to 0 to avoid false Red triggers on the first update.
        if day_open_value and day_open_value > 0:
            daily_loss = max(0.0, (day_open_value - current_value) / day_open_value)
        else:
            daily_loss = 0.0
        self._prev_day_value = current_value

        # Determine level
        old_level = self._level

        if self._manual_lock:
            new_level = BreakerLevel.RED
        elif drawdown >= _RED_DRAWDOWN or daily_loss >= _RED_DAILY_LOSS:
            new_level = BreakerLevel.RED
        elif drawdown >= _ORANGE_DRAWDOWN:
            new_level = BreakerLevel.ORANGE
        elif drawdown >= _YELLOW_DRAWDOWN:
            new_level = BreakerLevel.YELLOW
        else:
            new_level = BreakerLevel.CLEAR

        if new_level != old_level:
            self._level = new_level
            if new_level != BreakerLevel.CLEAR:
                self._activated_at = datetime.now(timezone.utc).isoformat()
            else:
                self._activated_at = None
            self._on_level_change(old_level, new_level, drawdown, daily_loss)

        return self._build_status(drawdown, daily_loss)

    def is_trade_blocked(self) -> bool:
        return self._level in (BreakerLevel.ORANGE, BreakerLevel.RED)

    def size_multiplier(self) -> float:
        if self._level == BreakerLevel.RED:
            return 0.0
        if self._level == BreakerLevel.ORANGE:
            return 0.0
        if self._level == BreakerLevel.YELLOW:
            return 0.5
        return 1.0

    def regime_override(self) -> Optional[str]:
        """Returns "Crisis" when Red breaker is active."""
        return "Crisis" if self._level == BreakerLevel.RED else None

    def reset_manual(self, reason: str = "manual operator unlock") -> None:
        """Operator unlock — clears the manual lock and resets to CLEAR."""
        logger.warning("CircuitBreaker: manual reset — %s", reason)
        self._manual_lock = False
        self._level = BreakerLevel.CLEAR
        self._activated_at = None
        self._persist_event(
            level="clear",
            drawdown_pct=0.0,
            daily_loss_pct=0.0,
            reason=reason,
            size_multiplier=1.0,
            new_trades_allowed=True,
        )

    def status(self) -> BreakerStatus:
        drawdown = (self._peak - self._current_value) / self._peak if self._peak > 0 else 0.0
        day_loss = 0.0  # last known daily loss not tracked without calling update()
        return self._build_status(drawdown, day_loss)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_status(self, drawdown: float, daily_loss: float) -> BreakerStatus:
        level = self._level
        mult = self.size_multiplier()
        allowed = not self.is_trade_blocked()
        manual = level == BreakerLevel.RED

        if level == BreakerLevel.CLEAR:
            msg = "All systems normal"
        elif level == BreakerLevel.YELLOW:
            msg = f"Yellow: {drawdown:.1%} drawdown — position sizes halved"
        elif level == BreakerLevel.ORANGE:
            msg = f"Orange: {drawdown:.1%} drawdown — new trades suspended"
        else:
            msg = (
                f"RED ALERT: {drawdown:.1%} drawdown / {daily_loss:.1%} daily loss — "
                "full trading block active, manual unlock required"
            )

        return BreakerStatus(
            level=level,
            drawdown_pct=round(drawdown * 100, 2),
            daily_loss_pct=round(daily_loss * 100, 2),
            peak_value=self._peak,
            current_value=self._current_value,
            size_multiplier=mult,
            new_trades_allowed=allowed,
            manual_unlock_required=manual,
            activated_at=self._activated_at,
            message=msg,
        )

    def _on_level_change(
        self,
        old_level: BreakerLevel,
        new_level: BreakerLevel,
        drawdown: float,
        daily_loss: float,
    ) -> None:
        logger.warning(
            "CircuitBreaker: %s → %s (drawdown=%.2f%%, daily_loss=%.2f%%)",
            old_level.value, new_level.value,
            drawdown * 100, daily_loss * 100,
        )

        if new_level == BreakerLevel.RED:
            self._manual_lock = True
            self._force_crisis_regime()

        self._persist_event(
            level=new_level.value,
            drawdown_pct=drawdown,
            daily_loss_pct=daily_loss,
            reason=f"Level escalated: {old_level.value} → {new_level.value}",
            size_multiplier=self.size_multiplier(),
            new_trades_allowed=not self.is_trade_blocked(),
        )

    def _force_crisis_regime(self) -> None:
        """Push 'Crisis' into the ApexGlobalRegime table."""
        if self._db is None:
            return
        try:
            from app.backend.database.models import ApexGlobalRegime

            row = ApexGlobalRegime(
                ticker="GLOBAL",
                trend_regime="Crisis",
                volatility_regime="extreme",
                adx=100.0,
                vix_level=80.0,
                confidence=1.0,
                source="circuit_breaker",
            )
            self._db.add(row)
            self._db.commit()
        except Exception as exc:  # noqa: BLE001
            logger.warning("CircuitBreaker: failed to set Crisis regime: %s", exc)
            if self._db:
                try:
                    self._db.rollback()
                except Exception:
                    pass

    def _persist_event(
        self,
        level: str,
        drawdown_pct: float,
        daily_loss_pct: float,
        reason: str,
        size_multiplier: float,
        new_trades_allowed: bool,
    ) -> None:
        if self._db is None:
            return
        try:
            from app.backend.database.models import GovernanceEvent

            row = GovernanceEvent(
                agent_name="SYSTEM",
                action=f"circuit_breaker_{level}",
                reason=reason,
                old_weight=1.0,
                new_weight=size_multiplier,
            )
            self._db.add(row)
            self._db.commit()
        except Exception as exc:  # noqa: BLE001
            logger.warning("CircuitBreaker: failed to persist event: %s", exc)
            if self._db:
                try:
                    self._db.rollback()
                except Exception:
                    pass
