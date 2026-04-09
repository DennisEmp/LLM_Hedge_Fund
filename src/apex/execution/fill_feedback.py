"""Fill Feedback — execution quality scoring and rolling efficiency tracking.

Responsibilities:
  1. Record every FillReport into the FillRecord DB table.
  2. Compute execution_quality_score in basis points:
       score_bps = (VWAP_benchmark - fill_price) / VWAP_benchmark * 10_000
       (positive = better than VWAP, negative = worse)
  3. Compute rolling execution_efficiency_7d (7-day EMA of quality scores).
  4. Feed the rolling metric into the L7 ReflectiveAgent context.
"""
from __future__ import annotations

import logging
from collections import deque
from datetime import datetime, timezone
from typing import Optional

from .executor import FillReport

logger = logging.getLogger(__name__)

_EFFICIENCY_WINDOW = 7          # days
_EMA_ALPHA = 2.0 / (_EFFICIENCY_WINDOW + 1)   # EMA smoothing factor
_VWAP_SLIPPAGE_FLOOR_BPS = -50  # cap extreme outliers


class FillFeedback:
    """Tracks execution quality across all fills during a session.

    This object is intended to be a session-level singleton.  The DB writes
    are best-effort (failures are logged, not raised) so that live trading is
    never blocked by a DB error.

    Parameters
    ----------
    db : SQLAlchemy session, or None for in-memory-only mode.
    """

    def __init__(self, db=None) -> None:
        self._db = db
        self._recent_scores: deque[float] = deque(maxlen=_EFFICIENCY_WINDOW * 10)
        self._ema: Optional[float] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record(
        self,
        fill: FillReport,
        vwap_price: Optional[float] = None,
        ticker: str = "",
        strategy: str = "",
    ) -> dict:
        """Record a fill, compute quality score, update rolling EMA.

        Parameters
        ----------
        fill : FillReport
        vwap_price : VWAP benchmark for the bar.  If None, the order_price
                     is used as benchmark (neutral score).
        ticker : str
        strategy : str

        Returns
        -------
        dict with quality_score_bps, ema_7d, fill metadata
        """
        benchmark = vwap_price if vwap_price and vwap_price > 0 else fill.order_price

        # Positive if we beat VWAP (filled below for BUY, above for SELL)
        if fill.direction == "long":
            raw_score = (benchmark - fill.fill_price) / benchmark * 10_000.0
        else:
            raw_score = (fill.fill_price - benchmark) / benchmark * 10_000.0

        score = max(raw_score, _VWAP_SLIPPAGE_FLOOR_BPS)

        # Update EMA
        if self._ema is None:
            self._ema = score
        else:
            self._ema = _EMA_ALPHA * score + (1 - _EMA_ALPHA) * self._ema

        self._recent_scores.append(score)

        result = {
            "ticker": ticker or fill.ticker,
            "strategy": strategy,
            "direction": fill.direction,
            "quantity": fill.quantity,
            "order_price": fill.order_price,
            "fill_price": fill.fill_price,
            "vwap_benchmark": benchmark,
            "quality_score_bps": round(score, 2),
            "execution_efficiency_7d": round(self._ema, 2),
            "slippage_bps": fill.slippage_bps,
            "commission_cost": fill.commission_cost,
            "total_cost": fill.total_cost,
            "execution_mode": fill.execution_mode.value,
            "timestamp": fill.timestamp.isoformat(),
        }

        self._persist(result)
        return result

    @property
    def execution_efficiency_7d(self) -> Optional[float]:
        """Current 7-day EMA of execution quality score (bps)."""
        return round(self._ema, 2) if self._ema is not None else None

    def reflective_context(self) -> dict:
        """Return a summary dict suitable for injection into L7 ReflectiveAgent."""
        if not self._recent_scores:
            return {"execution_efficiency_7d_bps": None, "fill_count": 0}
        return {
            "execution_efficiency_7d_bps": self.execution_efficiency_7d,
            "fill_count": len(self._recent_scores),
            "avg_quality_score_bps": round(
                sum(self._recent_scores) / len(self._recent_scores), 2
            ),
        }

    # ------------------------------------------------------------------
    # DB persistence (best-effort)
    # ------------------------------------------------------------------

    def _persist(self, record: dict) -> None:
        if self._db is None:
            return
        try:
            from app.backend.database.models import FillRecord as FillRecordModel

            row = FillRecordModel(
                ticker=record["ticker"],
                strategy=record.get("strategy", ""),
                direction=record["direction"],
                quantity=record["quantity"],
                order_price=record["order_price"],
                fill_price=record["fill_price"],
                vwap_benchmark=record["vwap_benchmark"],
                quality_score_bps=record["quality_score_bps"],
                execution_efficiency_7d=record["execution_efficiency_7d"],
                slippage_bps=record["slippage_bps"],
                commission_cost=record["commission_cost"],
                total_cost=record["total_cost"],
                execution_mode=record["execution_mode"],
            )
            self._db.add(row)
            self._db.commit()
        except Exception as exc:  # noqa: BLE001
            logger.warning("FillFeedback: failed to persist fill record: %s", exc)
            if self._db:
                try:
                    self._db.rollback()
                except Exception:
                    pass
