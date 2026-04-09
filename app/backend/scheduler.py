"""
APScheduler setup for APEX background jobs.

Jobs registered here:
  apex_regime_update  — Every hour, Mon–Fri 09:00–17:00 ET
                        Calls detect_global_regime() and persists to DB.

Usage (from main.py):
    from app.backend.scheduler import scheduler, init_scheduler
    init_scheduler()
    scheduler.start()    # on startup
    scheduler.shutdown() # on shutdown

The scheduler instance is a module-level singleton so it can be stopped
cleanly from the FastAPI lifespan event.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

logger = logging.getLogger(__name__)

# Module-level singleton — imported and started by main.py
scheduler = AsyncIOScheduler(timezone="America/New_York")


# ─── Job implementations ──────────────────────────────────────────────────────

def _run_regime_update() -> None:
    """
    Synchronous job function executed by APScheduler in a thread pool.

    1. Fetches fresh SPY + VIX data from Polygon.io
    2. Computes global regime
    3. Persists to apex_global_regimes table
    """
    from app.backend.database.connection import SessionLocal
    from src.apex.layer0.global_regime import detect_global_regime, persist_regime

    polygon_key = os.environ.get("POLYGON_API_KEY")
    db = SessionLocal()
    try:
        result = detect_global_regime(api_key=polygon_key)
        regime_id = persist_regime(db, result)
        logger.info(
            "[Scheduler] Regime updated: %s / %s (VIX=%.1f) → row id=%d",
            result.trend,
            result.volatility_regime,
            result.vix or 0,
            regime_id,
        )
    except Exception as e:
        logger.error("[Scheduler] Regime update failed: %s", e)
    finally:
        db.close()


# ─── Scheduler bootstrap ──────────────────────────────────────────────────────

def init_scheduler() -> AsyncIOScheduler:
    """
    Register all APEX background jobs and return the scheduler.
    Call this once during app startup BEFORE scheduler.start().
    """
    # ── Layer 0: global regime — every hour, market hours ET ─────────────────
    scheduler.add_job(
        func=_run_regime_update,
        trigger=CronTrigger(
            day_of_week="mon-fri",
            hour="9-17",
            minute="0",
            timezone="America/New_York",
        ),
        id="apex_regime_update",
        name="APEX Global Regime Update",
        replace_existing=True,
        misfire_grace_time=300,   # allow up to 5 min late execution
    )

    # Run once immediately at startup so the DB is seeded before any APEX call
    scheduler.add_job(
        func=_run_regime_update,
        trigger="date",           # one-time, fires immediately when scheduler starts
        id="apex_regime_boot",
        name="APEX Regime Boot Seed",
        replace_existing=True,
    )

    logger.info("[Scheduler] APEX jobs registered: apex_regime_update (hourly, ET 09-17 Mon-Fri)")
    return scheduler
