"""Portfolio routes — Gap 7D.

GET /portfolio/multi-asset  — snapshot of multi-asset allocation + heat + correlation
"""
from __future__ import annotations

import os
from typing import List, Optional

from fastapi import APIRouter, Query
from pydantic import BaseModel

router = APIRouter(prefix="/portfolio")


class PositionInput(BaseModel):
    ticker: str
    asset_class: str = "equity"   # "equity" | "crypto" | "futures"
    market_value: float           # signed (negative = short)


class MultiAssetRequest(BaseModel):
    positions: List[PositionInput] = []
    portfolio_value: float = 100_000.0
    api_key: Optional[str] = None


@router.post("/multi-asset")
def get_multi_asset_snapshot(req: MultiAssetRequest):
    """
    Build and return a MultiAssetSnapshot for the provided position list.

    Body example:
      {
        "positions": [
          {"ticker": "AAPL", "asset_class": "equity", "market_value": 15000},
          {"ticker": "BTC/USDT", "asset_class": "crypto", "market_value": 8000}
        ],
        "portfolio_value": 100000
      }
    """
    from src.agents.multi_asset_portfolio import build_snapshot, snapshot_to_state_dict

    api_key = req.api_key or os.environ.get("POLYGON_API_KEY", "")
    positions = [p.model_dump() for p in req.positions]

    snap = build_snapshot(positions, req.portfolio_value, api_key=api_key)
    return {
        "timestamp": snap.timestamp.isoformat(),
        "portfolio_value": snap.portfolio_value,
        "allocation": {
            "equity": snap.equity_weight,
            "crypto": snap.crypto_weight,
            "futures": snap.futures_weight,
            "cash": snap.cash_weight,
        },
        "portfolio_heat": snap.portfolio_heat,
        "heat_blocked": snap.heat_blocked,
        "btc_spy_correlation": snap.btc_spy_correlation,
        "correlation_stress": snap.correlation_stress,
        "exposure_scalar": snap.exposure_scalar,
        "hrp_weights": snap.hrp_weights,
        "budget_violations": snap.budget_violations,
        "notes": snap.notes,
        "positions": [
            {
                "ticker": p.ticker,
                "asset_class": p.asset_class,
                "market_value": p.market_value,
                "abs_weight": p.abs_weight,
            }
            for p in snap.positions
        ],
    }
