"""
Learning service — orchestrates the full intelligence pipeline.

Called by:
  - graph.py (pre-processing step): run_regime_preprocessing()
  - hedge_fund.py route (post-completion): trigger_learning_async()
  - backtest_service.py (post-run): run_walkforward()
  - learning route: manual endpoints
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class LearningService:
    def __init__(self, db):
        self.db = db

    # ─── Regime pre-processing ─────────────────────────────────────────────

    def run_regime_preprocessing(
        self,
        tickers: list[str],
        prices_by_ticker: dict[str, pd.DataFrame],
    ) -> dict[str, dict]:
        """
        Detect regimes for all tickers and persist to DB.

        Returns dict: {ticker: {"regime": str, "confidence": float,
                                "consecutive_sessions": int,
                                "params": dict_for_risk_manager}}
        """
        from src.learning.regime_detector import detect_regime, get_regime_params
        from app.backend.repositories.learning_repository import LearningRepository

        repo = LearningRepository(self.db)
        regimes: dict[str, dict] = {}

        for ticker in tickers:
            prices_df = prices_by_ticker.get(ticker)

            # Try to load cached HMM params from DB
            cached_regime_row = repo.get_regime(ticker)
            cached_params = None
            if cached_regime_row and cached_regime_row.regime_params:
                cached_params = cached_regime_row.regime_params

            result = detect_regime(prices_df, ticker=ticker, cached_params=cached_params)

            # Persist result
            repo.upsert_regime(
                ticker=ticker,
                regime=result.regime,
                confidence=result.confidence,
                consecutive_sessions=result.consecutive_sessions,
                regime_params=result.serialisable_params,
            )

            risk_params = get_regime_params(result.regime)
            regimes[ticker] = {
                "regime": result.regime,
                "confidence": result.confidence,
                "consecutive_sessions": result.consecutive_sessions,
                **risk_params,
            }
            logger.info("Regime for %s: %s (conf %.2f, %d consecutive)",
                        ticker, result.regime, result.confidence, result.consecutive_sessions)

        return regimes

    # ─── Kelly + HRP pre-processing ─────────────────────────────────────────

    def compute_sizing_metadata(
        self,
        tickers: list[str],
        regimes: dict[str, dict],
        returns_df: Optional[pd.DataFrame] = None,
    ) -> dict:
        """
        Compute Kelly sizing and HRP weights for all tickers.
        Returns a metadata dict injected into state["metadata"]["sizing"].
        """
        from src.learning.kelly_dynamic import compute_kelly_batch
        from src.learning.hrp import compute_hrp_weights

        regime_map = {t: regimes.get(t, {}).get("regime", "unknown") for t in tickers}

        # Kelly per ticker
        kelly_results = compute_kelly_batch(self.db, tickers, regime_map)
        kelly_sizes = {t: r.kelly_size for t, r in kelly_results.items()}

        # HRP weights (only if ≥ 2 tickers and returns available)
        hrp_weights: dict[str, float] = {}
        if len(tickers) >= 2 and returns_df is not None and not returns_df.empty:
            try:
                hrp_weights = compute_hrp_weights(returns_df[tickers] if set(tickers).issubset(returns_df.columns) else returns_df)
            except Exception as e:
                logger.warning("HRP computation failed: %s", e)

        return {
            "kelly_sizes": kelly_sizes,
            "hrp_weights": hrp_weights,
            "kelly_details": {t: r.__dict__ for t, r in kelly_results.items()},
        }

    # ─── Async learning loop trigger ──────────────────────────────────────────

    async def trigger_learning_async(
        self,
        closed_trade_id: int,
        anthropic_api_key: Optional[str] = None,
    ) -> None:
        """Fire-and-forget: start the learning loop for a closed trade."""
        from src.learning.learning_loop import run_learning_loop
        from app.backend.database.connection import SessionLocal

        asyncio.create_task(
            run_learning_loop(
                closed_trade_id=closed_trade_id,
                db_session_factory=SessionLocal,
                api_key=anthropic_api_key,
            )
        )
        logger.info("Learning loop triggered for trade %d", closed_trade_id)

    # ─── Walk-forward ──────────────────────────────────────────────────────────

    def run_walkforward(
        self,
        portfolio_values: list[float],
        tickers: list[str],
        flow_run_id: Optional[int] = None,
        n_permutations: int = 1000,
    ) -> dict:
        """Run permutation test and persist result. Returns result dict."""
        from src.learning.walkforward import run_permutation_test, persist_walkforward_result

        result = run_permutation_test(portfolio_values, n_permutations=n_permutations)
        persist_walkforward_result(self.db, result, tickers, flow_run_id)
        return result.to_dict()

    # ─── Memory context builder ───────────────────────────────────────────────

    def build_memory_contexts(
        self,
        tickers: list[str],
        state: dict,
    ) -> dict[str, str]:
        """Build per-domain memory contexts for injection into LLM calls."""
        from src.learning.memory_system import build_all_contexts
        try:
            return build_all_contexts(tickers, state, self.db)
        except Exception as e:
            logger.warning("Memory context build failed: %s", e)
            return {}

    # ─── Close trade helper ───────────────────────────────────────────────────

    def record_closed_trade(
        self,
        ticker: str,
        direction: str,
        entry_date: datetime,
        exit_date: datetime,
        entry_price: float,
        exit_price: float,
        quantity: int,
        analyst_signals_at_entry: dict,
        regime_at_entry: Optional[str],
        flow_run_id: Optional[int] = None,
    ) -> int:
        """Persist a closed trade. Returns the new trade ID."""
        from src.learning.learning_loop import record_closed_trade
        return record_closed_trade(
            db=self.db,
            ticker=ticker,
            direction=direction,
            entry_date=entry_date,
            exit_date=exit_date,
            entry_price=entry_price,
            exit_price=exit_price,
            quantity=quantity,
            analyst_signals_at_entry=analyst_signals_at_entry,
            regime_at_entry=regime_at_entry,
            flow_run_id=flow_run_id,
        )
