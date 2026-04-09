"""Repository layer for all learning-related DB operations."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy.orm import Session
from sqlalchemy import desc

from app.backend.database.models import (
    ClosedTrade, BayesianWinRate, MarketRegime,
    LongTermMemory, LearningReflection, AgentSignalAccuracy, WalkForwardResult,
)


class LearningRepository:
    def __init__(self, db: Session):
        self.db = db

    # ── Closed trades ──────────────────────────────────────────────────────

    def get_closed_trades(self, ticker: Optional[str] = None, limit: int = 50) -> list:
        q = self.db.query(ClosedTrade).order_by(desc(ClosedTrade.closed_at))
        if ticker:
            q = q.filter(ClosedTrade.ticker == ticker)
        return q.limit(limit).all()

    def get_closed_trade(self, trade_id: int) -> Optional[ClosedTrade]:
        return self.db.query(ClosedTrade).filter(ClosedTrade.id == trade_id).first()

    # ── Bayesian win rates ─────────────────────────────────────────────────

    def get_all_win_rates(self) -> list:
        return self.db.query(BayesianWinRate).order_by(desc(BayesianWinRate.trade_count)).all()

    def get_win_rate(self, ticker: str) -> Optional[BayesianWinRate]:
        return self.db.query(BayesianWinRate).filter(BayesianWinRate.ticker == ticker).first()

    # ── Market regimes ─────────────────────────────────────────────────────

    def upsert_regime(self, ticker: str, regime: str, confidence: float,
                      consecutive_sessions: int, regime_params: dict) -> MarketRegime:
        row = self.db.query(MarketRegime).filter(MarketRegime.ticker == ticker).first()
        if row is None:
            row = MarketRegime(ticker=ticker, regime=regime, confidence=confidence,
                               consecutive_sessions=consecutive_sessions, regime_params=regime_params)
            self.db.add(row)
        else:
            row.regime = regime
            row.confidence = confidence
            row.consecutive_sessions = consecutive_sessions
            row.regime_params = regime_params
        self.db.commit()
        self.db.refresh(row)
        return row

    def get_regime(self, ticker: str) -> Optional[MarketRegime]:
        return self.db.query(MarketRegime).filter(MarketRegime.ticker == ticker).first()

    def get_all_regimes(self) -> list:
        return self.db.query(MarketRegime).all()

    # ── Long-term memory ───────────────────────────────────────────────────

    def get_long_term_lessons(self, domain: Optional[str] = None,
                               ticker: Optional[str] = None,
                               active_only: bool = True,
                               limit: int = 20) -> list:
        q = self.db.query(LongTermMemory)
        if active_only:
            q = q.filter(LongTermMemory.is_active == True)
        if domain:
            q = q.filter(LongTermMemory.domain == domain)
        if ticker:
            q = q.filter(LongTermMemory.ticker == ticker)
        return q.order_by(desc(LongTermMemory.confidence_score)).limit(limit).all()

    def deactivate_lesson(self, lesson_id: int) -> bool:
        row = self.db.query(LongTermMemory).filter(LongTermMemory.id == lesson_id).first()
        if not row:
            return False
        row.is_active = False
        self.db.commit()
        return True

    # ── Reflections ────────────────────────────────────────────────────────

    def get_reflections(self, limit: int = 20) -> list:
        return (self.db.query(LearningReflection)
                .order_by(desc(LearningReflection.created_at))
                .limit(limit).all())

    # ── Agent accuracy ─────────────────────────────────────────────────────

    def get_agent_accuracy_summary(self) -> list[dict]:
        """Return per-agent accuracy statistics across all closed trades."""
        rows = self.db.query(AgentSignalAccuracy).all()
        summary: dict[str, dict] = {}
        for row in rows:
            agent = row.agent_id
            if agent not in summary:
                summary[agent] = {"correct": 0, "total": 0}
            summary[agent]["total"] += 1
            if row.was_correct:
                summary[agent]["correct"] += 1

        result = []
        for agent, counts in summary.items():
            total = counts["total"]
            correct = counts["correct"]
            result.append({
                "agent_id": agent,
                "total_signals": total,
                "correct_signals": correct,
                "accuracy": round(correct / total, 4) if total > 0 else 0.0,
            })
        return sorted(result, key=lambda x: x["accuracy"], reverse=True)

    # ── Walk-forward ───────────────────────────────────────────────────────

    def get_latest_walkforward(self) -> Optional[WalkForwardResult]:
        return (self.db.query(WalkForwardResult)
                .order_by(desc(WalkForwardResult.created_at))
                .first())

    def get_walkforward_history(self, limit: int = 20) -> list:
        return (self.db.query(WalkForwardResult)
                .order_by(desc(WalkForwardResult.created_at))
                .limit(limit).all())
