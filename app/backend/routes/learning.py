"""
Learning intelligence API routes.

GET  /learning/regimes              — current regime per ticker
GET  /learning/win-rates            — Bayesian win rate per ticker
GET  /learning/memory               — long-term lessons (filterable)
DELETE /learning/memory/{id}        — deactivate a lesson
GET  /learning/accuracy             — per-agent signal accuracy
GET  /learning/reflections          — recent post-trade reflections
GET  /learning/trades               — closed trade history
GET  /learning/walkforward          — latest walk-forward result
GET  /learning/walkforward/history  — walk-forward history
POST /learning/walkforward/run      — manually trigger a walk-forward test
"""
from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Body
from sqlalchemy.orm import Session

from app.backend.database import get_db
from app.backend.repositories.learning_repository import LearningRepository

router = APIRouter(prefix="/learning")


# ─── Regimes ──────────────────────────────────────────────────────────────────

@router.get("/regimes")
async def get_regimes(db: Session = Depends(get_db)):
    """Return the current market regime for all tracked tickers."""
    repo = LearningRepository(db)
    rows = repo.get_all_regimes()
    return {
        "regimes": [
            {
                "ticker": r.ticker,
                "regime": r.regime,
                "confidence": round(r.confidence, 4),
                "consecutive_sessions": r.consecutive_sessions,
                "last_updated": r.last_updated.isoformat() if r.last_updated else None,
            }
            for r in rows
        ]
    }


# ─── Win rates ────────────────────────────────────────────────────────────────

@router.get("/win-rates")
async def get_win_rates(db: Session = Depends(get_db)):
    """Return Bayesian win-rate estimates for all tracked tickers."""
    repo = LearningRepository(db)
    rows = repo.get_all_win_rates()
    return {
        "win_rates": [
            {
                "ticker": r.ticker,
                "win_rate": round(r.alpha / (r.alpha + r.beta), 4),
                "alpha": r.alpha,
                "beta": r.beta,
                "trade_count": r.trade_count,
                "is_reliable": r.trade_count >= 20,
                "last_updated": r.last_updated.isoformat() if r.last_updated else None,
            }
            for r in rows
        ]
    }


# ─── Long-term memory ─────────────────────────────────────────────────────────

@router.get("/memory")
async def get_memory(
    domain: Optional[str] = None,
    ticker: Optional[str] = None,
    active_only: bool = True,
    limit: int = 50,
    db: Session = Depends(get_db),
):
    """Return long-term lessons, optionally filtered by domain/ticker."""
    repo = LearningRepository(db)
    rows = repo.get_long_term_lessons(domain=domain, ticker=ticker, active_only=active_only, limit=limit)
    return {
        "lessons": [
            {
                "id": r.id,
                "domain": r.domain,
                "ticker": r.ticker,
                "regime": r.regime,
                "signal_context": r.signal_context,
                "rule_text": r.rule_text,
                "confidence_score": r.confidence_score,
                "confirmation_count": r.confirmation_count,
                "is_active": r.is_active,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "last_confirmed_at": r.last_confirmed_at.isoformat() if r.last_confirmed_at else None,
            }
            for r in rows
        ]
    }


@router.delete("/memory/{lesson_id}")
async def deactivate_lesson(lesson_id: int, db: Session = Depends(get_db)):
    """Deactivate (soft-delete) a long-term memory lesson."""
    repo = LearningRepository(db)
    ok = repo.deactivate_lesson(lesson_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Lesson {lesson_id} not found.")
    return {"message": f"Lesson {lesson_id} deactivated."}


# ─── Agent accuracy ───────────────────────────────────────────────────────────

@router.get("/accuracy")
async def get_accuracy(db: Session = Depends(get_db)):
    """Return per-agent signal accuracy across all closed trades."""
    repo = LearningRepository(db)
    return {"accuracy": repo.get_agent_accuracy_summary()}


# ─── Reflections ──────────────────────────────────────────────────────────────

@router.get("/reflections")
async def get_reflections(limit: int = 20, db: Session = Depends(get_db)):
    """Return the most recent post-trade reflections."""
    repo = LearningRepository(db)
    rows = repo.get_reflections(limit=limit)
    return {
        "reflections": [
            {
                "id": r.id,
                "closed_trade_id": r.closed_trade_id,
                "reflection_text": r.reflection_text,
                "extracted_rules": r.extracted_rules,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    }


# ─── Closed trades ────────────────────────────────────────────────────────────

@router.get("/trades")
async def get_trades(
    ticker: Optional[str] = None,
    limit: int = 50,
    db: Session = Depends(get_db),
):
    """Return closed trade history."""
    repo = LearningRepository(db)
    rows = repo.get_closed_trades(ticker=ticker, limit=limit)
    return {
        "trades": [
            {
                "id": r.id,
                "ticker": r.ticker,
                "direction": r.direction,
                "entry_date": r.entry_date.isoformat() if r.entry_date else None,
                "exit_date": r.exit_date.isoformat() if r.exit_date else None,
                "entry_price": r.entry_price,
                "exit_price": r.exit_price,
                "quantity": r.quantity,
                "realized_pnl": round(r.realized_pnl, 2),
                "realized_pnl_pct": round(r.realized_pnl_pct * 100, 2),
                "regime_at_entry": r.regime_at_entry,
                "closed_at": r.closed_at.isoformat() if r.closed_at else None,
            }
            for r in rows
        ]
    }


# ─── Walk-forward ─────────────────────────────────────────────────────────────

@router.get("/walkforward")
async def get_latest_walkforward(db: Session = Depends(get_db)):
    """Return the most recent walk-forward test result."""
    repo = LearningRepository(db)
    row = repo.get_latest_walkforward()
    if not row:
        return {"result": None, "message": "No walk-forward test has been run yet."}
    return {
        "result": {
            "id": row.id,
            "strategy_sharpe": row.strategy_sharpe,
            "benchmark_sharpe_mean": row.benchmark_sharpe_mean,
            "benchmark_sharpe_std": row.benchmark_sharpe_std,
            "p_value": row.p_value,
            "n_permutations": row.n_permutations,
            "is_significant": row.is_significant,
            "tickers": row.tickers,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }
    }


@router.get("/walkforward/history")
async def get_walkforward_history(limit: int = 20, db: Session = Depends(get_db)):
    """Return walk-forward test history."""
    repo = LearningRepository(db)
    rows = repo.get_walkforward_history(limit=limit)
    return {
        "history": [
            {
                "id": r.id,
                "strategy_sharpe": r.strategy_sharpe,
                "p_value": r.p_value,
                "is_significant": r.is_significant,
                "tickers": r.tickers,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    }


@router.post("/walkforward/run")
async def run_walkforward_manual(
    portfolio_values: List[float] = Body(..., description="Ordered list of daily portfolio values"),
    tickers: List[str] = Body(...),
    n_permutations: int = Body(1000),
    db: Session = Depends(get_db),
):
    """Manually trigger a walk-forward permutation test."""
    from src.learning.walkforward import run_permutation_test, persist_walkforward_result

    if len(portfolio_values) < 10:
        raise HTTPException(status_code=400, detail="Need at least 10 portfolio value data points.")

    result = run_permutation_test(portfolio_values, n_permutations=n_permutations)
    persist_walkforward_result(db, result, tickers)

    return result.to_dict()
