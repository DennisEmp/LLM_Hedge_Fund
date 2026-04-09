"""
APEX Service — Main Orchestrator

Responsibilities:
  1. Build the initial ApexState from the incoming request
  2. Run the full APEX LangGraph (async wrapper over sync nodes)
  3. Persist ApexSignal to DB
  4. Optionally open an ApexTrade (paper trade)
  5. Trigger post-trade reflection on closed trades
  6. Provide helpers for the REST endpoints

All trades are paper_trade=True until Alpaca integration is activated.
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)


class ApexService:
    """
    Orchestrates a single APEX decision cycle for one ticker.
    """

    def __init__(self, db, api_keys: Optional[dict] = None):
        self.db = db
        self.api_keys = api_keys or {}

    # ─── Main entry point ─────────────────────────────────────────────────────

    async def run_cycle(self, ticker: str, timeframe: str = "15min") -> dict:
        """
        Run one full APEX decision cycle for the given ticker.

        Returns the final state dict (all layer outputs + final_decision).
        """
        from src.apex.graph import get_apex_graph

        t0 = time.perf_counter()

        now = datetime.now(timezone.utc)
        initial_state = {
            "ticker": ticker,
            "timeframe": timeframe,
            "current_date": now.strftime("%Y-%m-%d"),
            "current_time": now.strftime("%H:%M"),
            "api_keys": self.api_keys,
            "_db": self.db,
            # Reducer-initialised fields
            "global_regime": {},
            "swarm_reports": {},
            "swarm_consensus": {},
            "active_strategy": "",
            "strategy_params": {},
            "debate_history": [],
            "debate_verdict": {},
            "trade_proposal": {},
            "risk_assessment": {},
            "drl_signal": {},
            "similar_trades": [],
            "memory_context": "",
            "final_decision": {},
            "messages": [],
            "metadata": {},
        }

        graph = get_apex_graph()

        # LangGraph nodes are synchronous; run in executor to avoid blocking
        loop = asyncio.get_event_loop()
        final_state = await loop.run_in_executor(
            None,
            lambda: graph.invoke(initial_state)
        )

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        final_state["metadata"]["total_ms"] = elapsed_ms

        logger.info(
            "APEX cycle %s: %s in %dms",
            ticker,
            final_state.get("final_decision", {}).get("direction", "?"),
            elapsed_ms,
        )

        # Persist signal + optionally open trade
        signal_id = await self._persist_signal(ticker, timeframe, final_state, elapsed_ms)
        if final_state.get("final_decision", {}).get("proceed", False):
            await self._open_trade(ticker, final_state, signal_id)

        return final_state

    # ─── Signal persistence ────────────────────────────────────────────────────

    async def _persist_signal(
        self, ticker: str, timeframe: str, state: dict, elapsed_ms: int
    ) -> Optional[int]:
        if self.db is None:
            return None
        try:
            from app.backend.database.models import ApexSignal

            regime = state.get("global_regime", {})
            regime_id = regime.get("db_id")
            decision = state.get("final_decision", {})
            blocked = not decision.get("proceed", False)

            signal = ApexSignal(
                ticker=ticker,
                timeframe=timeframe,
                global_regime_id=regime_id,
                swarm_reports=state.get("swarm_reports"),
                swarm_consensus=state.get("swarm_consensus"),
                active_strategy=state.get("active_strategy"),
                strategy_params=state.get("strategy_params"),
                debate_verdict=state.get("debate_verdict"),
                trade_proposal=state.get("trade_proposal"),
                risk_assessment=state.get("risk_assessment"),
                drl_signal=state.get("drl_signal"),
                final_decision=decision,
                latency_ms=elapsed_ms,
                was_blocked=blocked,
                block_reason=decision.get("block_reason") if blocked else None,
            )
            self.db.add(signal)
            self.db.commit()
            self.db.refresh(signal)
            return signal.id
        except Exception as e:
            logger.error("ApexSignal persist failed: %s", e)
            return None

    # ─── Trade opening ─────────────────────────────────────────────────────────

    async def _open_trade(
        self, ticker: str, state: dict, signal_id: Optional[int]
    ) -> Optional[int]:
        if self.db is None:
            return None
        try:
            from app.backend.database.models import ApexTrade

            decision = state.get("final_decision", {})
            proposal = state.get("trade_proposal", {})
            regime = state.get("global_regime", {})

            trade = ApexTrade(
                signal_id=signal_id,
                ticker=ticker,
                direction=decision.get("direction", ""),
                strategy=state.get("active_strategy", ""),
                regime_at_entry=f"{regime.get('trend','?')}/{regime.get('volatility_regime','?')}",
                status="open",
                entry_date=datetime.now(timezone.utc),
                entry_price=decision.get("entry"),
                stop_price=decision.get("stop"),
                target1_price=decision.get("target1"),
                target2_price=decision.get("target2"),
                kelly_size=decision.get("final_size"),
                paper_trade=True,
            )
            self.db.add(trade)
            self.db.commit()
            self.db.refresh(trade)
            logger.info("Opened paper trade #%d: %s %s @ %s",
                        trade.id, decision.get("direction"), ticker, decision.get("entry"))
            return trade.id
        except Exception as e:
            logger.error("ApexTrade open failed: %s", e)
            return None

    # ─── Trade closing + reflection ────────────────────────────────────────────

    async def close_trade(
        self,
        trade_id: int,
        exit_price: float,
        exit_reason: str = "manual",
        pnl_pct: Optional[float] = None,
    ) -> dict:
        """
        Close an open APEX trade and trigger post-trade reflection.
        """
        if self.db is None:
            return {"error": "no database"}
        try:
            from app.backend.database.models import ApexTrade, ApexSignal
            from src.apex.layer7.reflective_agent import reflect_on_trade

            trade = self.db.query(ApexTrade).filter(ApexTrade.id == trade_id).first()
            if trade is None:
                return {"error": f"trade {trade_id} not found"}

            if trade.entry_price and exit_price:
                if trade.direction == "long":
                    raw_pnl_pct = (exit_price - trade.entry_price) / trade.entry_price
                else:
                    raw_pnl_pct = (trade.entry_price - exit_price) / trade.entry_price
                pnl = pnl_pct if pnl_pct is not None else raw_pnl_pct
            else:
                pnl = pnl_pct or 0.0

            trade.exit_price = exit_price
            trade.exit_date = datetime.now(timezone.utc)
            trade.status = "closed"
            trade.exit_reason = exit_reason
            trade.realized_pnl_pct = round(float(pnl), 6)
            if trade.kelly_size and trade.kelly_size > 0:
                # Scale to portfolio-level pnl
                trade.realized_pnl = round(float(pnl) * float(trade.kelly_size), 6)

            self.db.commit()

            # Fetch apex signal for reflection
            signal = None
            if trade.signal_id:
                signal = self.db.query(ApexSignal).filter(ApexSignal.id == trade.signal_id).first()

            apex_signal_dict = {}
            if signal:
                apex_signal_dict = {
                    "global_regime": {},  # not directly stored but approximate from trade
                    "swarm_reports": signal.swarm_reports or {},
                    "swarm_consensus": signal.swarm_consensus or {},
                    "debate_verdict": signal.debate_verdict or {},
                    "risk_assessment": signal.risk_assessment or {},
                    "drl_signal": signal.drl_signal or {},
                }

            trade_record = {
                "apex_trade_id": str(trade.id),
                "ticker": trade.ticker,
                "direction": trade.direction,
                "strategy": trade.strategy,
                "entry": trade.entry_price,
                "exit": exit_price,
                "pnl_pct": pnl,
                "trade_date": trade.entry_date.strftime("%Y-%m-%d") if trade.entry_date else "",
                "rr_ratio": 0.0,  # computed from signal if available
                "exit_reason": exit_reason,
            }

            if signal and signal.trade_proposal:
                tp = signal.trade_proposal
                trade_record["rr_ratio"] = tp.get("risk_reward_ratio", 0.0)

            api_key = self.api_keys.get("ANTHROPIC_API_KEY", "")
            loop = asyncio.get_event_loop()
            reflection = await loop.run_in_executor(
                None,
                lambda: reflect_on_trade(apex_signal_dict, trade_record, self.db, api_key)
            )

            logger.info("Trade #%d closed: %s pnl=%.2f%% reflection complete",
                        trade_id, exit_reason, pnl * 100)
            return {
                "trade_id": trade_id,
                "status": "closed",
                "pnl_pct": round(pnl * 100, 3),
                "reflection": reflection,
            }

        except Exception as e:
            logger.error("close_trade failed: %s", e)
            return {"error": str(e)}

    # ─── Helpers for REST endpoints ───────────────────────────────────────────

    def get_open_trades(self, ticker: Optional[str] = None) -> list[dict]:
        if self.db is None:
            return []
        try:
            from app.backend.database.models import ApexTrade
            q = self.db.query(ApexTrade).filter(ApexTrade.status == "open")
            if ticker:
                q = q.filter(ApexTrade.ticker == ticker)
            trades = q.order_by(ApexTrade.created_at.desc()).all()
            return [
                {
                    "id": t.id,
                    "ticker": t.ticker,
                    "direction": t.direction,
                    "strategy": t.strategy,
                    "entry_price": t.entry_price,
                    "stop_price": t.stop_price,
                    "target1_price": t.target1_price,
                    "kelly_size": t.kelly_size,
                    "entry_date": t.entry_date.isoformat() if t.entry_date else None,
                    "regime_at_entry": t.regime_at_entry,
                }
                for t in trades
            ]
        except Exception as e:
            logger.error("get_open_trades failed: %s", e)
            return []
