"""
APEX Intraday Trading API endpoints.

  GET  /apex/regime           — Latest global regime from DB
  GET  /apex/regime/history   — Last N regime snapshots
  POST /apex/regime/refresh   — Force a regime re-computation right now
  POST /apex/run              — Run the full APEX graph for a ticker (streaming SSE)
  GET  /apex/signals          — Recent APEX signals
  GET  /apex/trades           — APEX paper trades
  GET  /apex/agent-weights    — Current swarm agent weights
"""
from __future__ import annotations

import logging
import os

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.backend.database import get_db

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/apex")


# ─── Request models ───────────────────────────────────────────────────────────

class RunRequest(BaseModel):
    ticker: str
    timeframe: str = "15min"

class CloseTradeRequest(BaseModel):
    exit_price: float
    exit_reason: str = "manual"
    pnl_pct: float = None


# ─── APEX run ─────────────────────────────────────────────────────────────────

@router.post("/run")
async def run_apex(request: RunRequest, db: Session = Depends(get_db)):
    """
    Run the full APEX decision pipeline for a single ticker.

    Executes all 8 layers (memory preload → global regime → analyst swarm →
    strategy selection → debate → trader → risk team → DRL) and returns
    the final decision plus all intermediate layer outputs.
    """
    from app.backend.services.apex_service import ApexService

    api_keys = {
        "ANTHROPIC_API_KEY": os.environ.get("ANTHROPIC_API_KEY", ""),
        "POLYGON_API_KEY": os.environ.get("POLYGON_API_KEY", ""),
        "FINNHUB_API_KEY": os.environ.get("FINNHUB_API_KEY", ""),
    }

    # Gap 6E: PromptGuard — sanitize ticker before any processing
    from src.utils.prompt_guard import sanitize as pg_sanitize
    raw_ticker = request.ticker.upper().strip()
    ticker, sec_events = pg_sanitize(raw_ticker, context="ticker_input", max_length=20)
    ticker = ticker.strip()
    if sec_events:
        logger.warning("PromptGuard: injection attempt in ticker field: %s", sec_events)
        raise HTTPException(status_code=400, detail="Invalid ticker value")
    if not ticker:
        raise HTTPException(status_code=422, detail="ticker is required")

    # Validate ticker format (letters, dots, hyphens only — max 10 chars)
    import re as _re
    if not _re.match(r'^[A-Z0-9.\-]{1,10}$', ticker):
        raise HTTPException(status_code=422, detail=f"Invalid ticker format: {ticker!r}")

    try:
        svc = ApexService(db=db, api_keys=api_keys)
        state = await svc.run_cycle(ticker=ticker, timeframe=request.timeframe)
    except Exception as e:
        logger.error("APEX run failed for %s: %s", ticker, e)
        raise HTTPException(status_code=500, detail=str(e))

    decision = state.get("final_decision", {})
    return {
        "ticker": ticker,
        "timeframe": request.timeframe,
        "final_decision": decision,
        "global_regime": state.get("global_regime", {}),
        "swarm_consensus": state.get("swarm_consensus", {}),
        "active_strategy": state.get("active_strategy"),
        "debate_verdict": state.get("debate_verdict", {}),
        "risk_assessment": {
            "fund_manager": state.get("risk_assessment", {}).get("fund_manager", {}),
            "correlation_check": state.get("risk_assessment", {}).get("correlation_check", {}),
        },
        "drl_signal": state.get("drl_signal", {}),
        "latency_ms": state.get("metadata", {}).get("total_ms"),
    }


@router.post("/trades/{trade_id}/close")
async def close_trade(trade_id: int, request: CloseTradeRequest, db: Session = Depends(get_db)):
    """
    Close an open APEX paper trade and trigger post-trade reflection.
    """
    from app.backend.services.apex_service import ApexService

    api_keys = {
        "ANTHROPIC_API_KEY": os.environ.get("ANTHROPIC_API_KEY", ""),
    }
    svc = ApexService(db=db, api_keys=api_keys)
    result = await svc.close_trade(
        trade_id=trade_id,
        exit_price=request.exit_price,
        exit_reason=request.exit_reason,
        pnl_pct=request.pnl_pct,
    )
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


# ─── Regime endpoints ─────────────────────────────────────────────────────────

@router.get("/regime")
def get_latest_regime(db: Session = Depends(get_db)):
    """Return the most recently stored global regime snapshot."""
    from src.apex.layer0.global_regime import get_latest_regime
    regime = get_latest_regime(db)
    if regime is None:
        raise HTTPException(status_code=404, detail="No regime data available yet. Scheduler runs on first startup.")
    return regime


@router.get("/regime/history")
def get_regime_history(limit: int = 24, db: Session = Depends(get_db)):
    """Return the last N regime snapshots (default: 24 = last 24 hours)."""
    from app.backend.database.models import ApexGlobalRegime
    rows = db.query(ApexGlobalRegime).order_by(ApexGlobalRegime.id.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "trend": r.trend,
            "volatility_regime": r.volatility_regime,
            "vix": r.vix,
            "vix_percentile": r.vix_percentile,
            "vix_direction": r.vix_direction,
            "trend_strength": r.trend_strength,
            "spx_price": r.spx_price,
        }
        for r in rows
    ]


@router.post("/regime/refresh")
def force_regime_refresh(db: Session = Depends(get_db)):
    """Force an immediate regime re-computation and persist it."""
    from src.apex.layer0.global_regime import detect_global_regime, persist_regime
    polygon_key = os.environ.get("POLYGON_API_KEY")
    try:
        result = detect_global_regime(api_key=polygon_key)
        regime_id = persist_regime(db, result)
        return {"status": "ok", "regime_id": regime_id, **result.to_dict()}
    except Exception as e:
        logger.error("Force regime refresh failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ─── Signals ─────────────────────────────────────────────────────────────────

@router.get("/signals")
def get_signals(ticker: str = None, limit: int = 20, db: Session = Depends(get_db)):
    """Return recent APEX signals, optionally filtered by ticker."""
    from app.backend.database.models import ApexSignal
    q = db.query(ApexSignal).order_by(ApexSignal.id.desc())
    if ticker:
        q = q.filter(ApexSignal.ticker == ticker.upper())
    rows = q.limit(limit).all()
    return [
        {
            "id": r.id,
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "ticker": r.ticker,
            "timeframe": r.timeframe,
            "active_strategy": r.active_strategy,
            "debate_verdict": r.debate_verdict,
            "final_decision": r.final_decision,
            "was_blocked": r.was_blocked,
            "block_reason": r.block_reason,
            "latency_ms": r.latency_ms,
        }
        for r in rows
    ]


# ─── Trades ───────────────────────────────────────────────────────────────────

@router.get("/trades")
def get_trades(ticker: str = None, status: str = None, limit: int = 50, db: Session = Depends(get_db)):
    """Return APEX paper trades."""
    from app.backend.database.models import ApexTrade
    q = db.query(ApexTrade).order_by(ApexTrade.id.desc())
    if ticker:
        q = q.filter(ApexTrade.ticker == ticker.upper())
    if status:
        q = q.filter(ApexTrade.status == status)
    rows = q.limit(limit).all()
    return [
        {
            "id": r.id,
            "ticker": r.ticker,
            "direction": r.direction,
            "strategy": r.strategy,
            "status": r.status,
            "entry_price": r.entry_price,
            "exit_price": r.exit_price,
            "stop_price": r.stop_price,
            "target1_price": r.target1_price,
            "kelly_size": r.kelly_size,
            "realized_pnl": r.realized_pnl,
            "realized_pnl_pct": r.realized_pnl_pct,
            "regime_at_entry": r.regime_at_entry,
            "entry_date": r.entry_date.isoformat() if r.entry_date else None,
            "exit_date": r.exit_date.isoformat() if r.exit_date else None,
        }
        for r in rows
    ]


# ─── Agent weights ────────────────────────────────────────────────────────────

@router.get("/agent-weights")
def get_agent_weights(db: Session = Depends(get_db)):
    """Return current swarm agent weights (updated by Layer 7)."""
    from app.backend.database.models import SwarmAgentWeight
    rows = db.query(SwarmAgentWeight).order_by(SwarmAgentWeight.agent_name).all()
    return [
        {
            "agent_name": r.agent_name,
            "regime": r.regime,
            "weight": r.weight,
            "accuracy": r.accuracy,
            "sample_count": r.sample_count,
            "updated_at": r.updated_at.isoformat() if r.updated_at else None,
        }
        for r in rows
    ]
