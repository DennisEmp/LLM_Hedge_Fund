"""
Layer 7 — Vector Memory (ChromaDB)

Provides semantic retrieval of similar past trades to inform the Debate Chamber
(Layer 3) with pattern memory:  "In similar setups, what happened?"

Collection: "apex_trades"
Each document = one completed APEX trade.

Document format:
  text:     "{direction} trade on {ticker} via {strategy}. Regime: {trend}/{vol}.
             {debate_summary}. R:R={rr_ratio:.2f}. Outcome: {outcome_label}."
  metadata: ticker, direction, strategy, trend, volatility_regime, vix, rr_ratio,
            pnl_pct, outcome (win/loss/break_even), debate_verdict,
            debate_confidence, trade_date

Usage:
  mem = ApexVectorMemory()
  mem.add_trade(trade_record)                        # after trade closes
  similar = mem.query_similar(regime, strategy,      # before debate
                              description, k=3)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_COLLECTION_NAME = "apex_trades"
_CHROMA_PATH = str(Path(__file__).parent.parent.parent.parent / "data" / "chromadb")


class ApexVectorMemory:
    """
    ChromaDB-backed semantic memory for APEX trades.

    Lazy-initialised: ChromaDB is only imported and connected on first use.
    Falls back to a no-op if ChromaDB is not installed.
    """

    def __init__(self, path: str = _CHROMA_PATH):
        self._path = path
        self._client = None
        self._collection = None

    # ─── Lazy init ────────────────────────────────────────────────────────────

    def _init(self):
        if self._collection is not None:
            return True
        try:
            import chromadb
            Path(self._path).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=self._path)
            self._collection = self._client.get_or_create_collection(
                name=_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("ChromaDB initialised at %s (collection=%s, count=%d)",
                        self._path, _COLLECTION_NAME, self._collection.count())
            return True
        except ImportError:
            logger.warning("ChromaDB not installed — vector memory disabled")
            return False
        except Exception as e:
            logger.error("ChromaDB init failed: %s", e)
            return False

    # ─── Add trade ────────────────────────────────────────────────────────────

    def add_trade(self, trade: dict) -> bool:
        """
        Add a completed trade to vector memory.

        trade keys (required): ticker, direction, strategy, trend, volatility_regime,
                               debate_verdict, debate_confidence, rr_ratio, pnl_pct,
                               trade_date, apex_trade_id
        Optional: vix, debate_summary
        """
        if not self._init():
            return False
        try:
            trade_id = str(trade.get("apex_trade_id", trade.get("trade_date", "unknown")))
            pnl = float(trade.get("pnl_pct", 0.0))
            outcome = "win" if pnl > 0.001 else ("loss" if pnl < -0.001 else "break_even")
            debate_summary = trade.get("debate_summary", "")

            text = (
                f"{trade.get('direction','?')} trade on {trade.get('ticker','?')} "
                f"via {trade.get('strategy','?')}. "
                f"Regime: {trade.get('trend','?')}/{trade.get('volatility_regime','?')}. "
                f"Debate: {trade.get('debate_verdict','?')} (conf={trade.get('debate_confidence',0)}). "
                f"R:R={float(trade.get('rr_ratio', 0)):.2f}. "
                f"Outcome: {outcome} ({pnl*100:+.2f}%). "
                f"{debate_summary}"
            )

            metadata = {
                "ticker": str(trade.get("ticker", "")),
                "direction": str(trade.get("direction", "")),
                "strategy": str(trade.get("strategy", "")),
                "trend": str(trade.get("trend", "")),
                "volatility_regime": str(trade.get("volatility_regime", "")),
                "vix": float(trade.get("vix", 0.0)),
                "rr_ratio": float(trade.get("rr_ratio", 0.0)),
                "pnl_pct": float(pnl),
                "outcome": outcome,
                "debate_verdict": str(trade.get("debate_verdict", "")),
                "debate_confidence": int(trade.get("debate_confidence", 0)),
                "trade_date": str(trade.get("trade_date", "")),
            }

            self._collection.upsert(
                ids=[trade_id],
                documents=[text],
                metadatas=[metadata],
            )
            logger.info("Vector memory: added trade %s (%s %s %s)",
                        trade_id, outcome, trade.get("direction"), trade.get("ticker"))
            return True

        except Exception as e:
            logger.error("Vector memory add_trade failed: %s", e)
            return False

    # ─── Query similar trades ─────────────────────────────────────────────────

    def query_similar(
        self,
        regime: dict,
        strategy: str,
        description: str,
        k: int = 3,
    ) -> list[dict]:
        """
        Retrieve k most similar past trades.

        Returns list of dicts with keys: text, metadata, distance.
        Returns [] if ChromaDB unavailable or no matches.
        """
        if not self._init():
            return []
        try:
            query_text = (
                f"trade via {strategy}. "
                f"Regime: {regime.get('trend','?')}/{regime.get('volatility_regime','?')}. "
                f"{description}"
            )

            count = self._collection.count()
            if count == 0:
                return []

            results = self._collection.query(
                query_texts=[query_text],
                n_results=min(k, count),
                include=["documents", "metadatas", "distances"],
            )

            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            dists = results.get("distances", [[]])[0]

            return [
                {"text": d, "metadata": m, "distance": dist}
                for d, m, dist in zip(docs, metas, dists)
            ]

        except Exception as e:
            logger.error("Vector memory query failed: %s", e)
            return []

    # ─── Format context for Debate Chamber ───────────────────────────────────

    def format_memory_context(self, similar_trades: list[dict]) -> str:
        """
        Format query results as a compact string for injection into the debate brief.
        """
        if not similar_trades:
            return ""
        lines = []
        for i, trade in enumerate(similar_trades, 1):
            meta = trade.get("metadata", {})
            lines.append(
                f"{i}. {meta.get('direction','?').upper()} {meta.get('ticker','?')} "
                f"via {meta.get('strategy','?')} | "
                f"R:R={meta.get('rr_ratio', 0):.2f} | "
                f"Outcome: {meta.get('outcome','?')} ({meta.get('pnl_pct',0)*100:+.2f}%) | "
                f"Regime: {meta.get('trend','?')}/{meta.get('volatility_regime','?')}"
            )
        return "\n".join(lines)

    def get_stats(self) -> dict:
        if not self._init():
            return {"available": False, "count": 0}
        try:
            return {"available": True, "count": self._collection.count()}
        except Exception:
            return {"available": False, "count": 0}


# ─── Singleton accessor ───────────────────────────────────────────────────────

_memory_instance: Optional[ApexVectorMemory] = None


def get_vector_memory() -> ApexVectorMemory:
    global _memory_instance
    if _memory_instance is None:
        _memory_instance = ApexVectorMemory()
    return _memory_instance
