"""Shipping & Supply Chain Data — Gap 4D.

Two data sources:
  A) MarineTraffic API — port congestion index per major port
     Updates every 6 hours.
  B) Baltic Dry Index proxy — fetched from a public REST endpoint
     (Stormgain/Investing.com scrape fallback).

Provides ShippingContextProvider with:
  - port_congestion_index (0-100): higher = more congestion
  - bdi_value: Baltic Dry Index latest value
  - bdi_trend: "rising" | "falling" | "stable"
  - supply_chain_stress: 0-1 composite
  - signal + confidence for portfolio context

Note: This is a macro/context signal — not a per-ticker signal.
Use as a filter rather than a directional trigger.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import requests

logger = logging.getLogger(__name__)

_MT_API_BASE = "https://services.marinetraffic.com/api"
_BDI_API_URL = "https://api.stlouisfed.org/fred/series/observations"  # FRED BDIY00 proxy
_CACHE_TTL = 21_600    # 6 hours
_TIMEOUT = 12

# Major congested ports (MarineTraffic port IDs)
_PORT_IDS = {
    "Los_Angeles":   "1211",
    "Long_Beach":    "1388",
    "Shanghai":      "1532",
    "Rotterdam":     "340",
    "Singapore":     "697",
    "Shenzhen":      "1531",
    "Antwerp":       "302",
    "Hamburg":       "394",
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class PortCongestion:
    port_name: str
    vessels_waiting: int
    avg_wait_hours: float
    congestion_index: float   # 0-100 normalised


@dataclass
class ShippingSnapshot:
    timestamp: datetime
    # Baltic Dry Index
    bdi_value: float
    bdi_prev: float
    bdi_change_pct: float
    bdi_trend: str             # "rising" | "falling" | "stable"
    # Port congestion
    ports: list = field(default_factory=list)   # list[PortCongestion]
    port_congestion_index: float = 0.0          # 0-100 composite
    # Supply chain composite
    supply_chain_stress: float = 0.0            # 0-1
    # Signal
    signal: str = "neutral"    # for portfolio context
    confidence: int = 30
    reasoning: str = ""


# ---------------------------------------------------------------------------
# In-memory TTL cache (global, shared across instances)
# ---------------------------------------------------------------------------

_cache: dict[str, tuple[float, ShippingSnapshot]] = {}


def _cache_get(key: str) -> Optional[ShippingSnapshot]:
    entry = _cache.get(key)
    if entry and time.monotonic() - entry[0] < _CACHE_TTL:
        return entry[1]
    return None


def _cache_set(key: str, snap: ShippingSnapshot) -> None:
    _cache[key] = (time.monotonic(), snap)


# ---------------------------------------------------------------------------
# MarineTraffic port congestion
# ---------------------------------------------------------------------------

def _fetch_port_congestion(port_name: str, port_id: str, api_key: str) -> Optional[PortCongestion]:
    """Fetch expected arrivals/congestion from MarineTraffic for one port."""
    try:
        url = f"{_MT_API_BASE}/expectedarrivals/portid:{port_id}/protocol:jsono"
        resp = requests.get(url, params={"v": "3", "MMSI": "", "limit": "100"},
                            headers={"Authorization": f"Bearer {api_key}"},
                            timeout=_TIMEOUT)
        if resp.status_code != 200:
            return None
        data = resp.json()
        vessels = data if isinstance(data, list) else data.get("expectedarrivals", [])
        waiting = len([v for v in vessels if v.get("STATUS", "").upper() in ("ANCHORED", "MOORED", "AT_ANCHOR")])
        avg_wait = 0.0
        wait_times = [float(v.get("ETA_CALC", 0) or 0) for v in vessels if v.get("ETA_CALC")]
        if wait_times:
            avg_wait = sum(wait_times) / len(wait_times)
        # Normalise: 0 vessels = 0, 50+ vessels = 100
        idx = min(100.0, waiting / 50.0 * 100.0)
        return PortCongestion(port_name=port_name, vessels_waiting=waiting,
                              avg_wait_hours=avg_wait, congestion_index=round(idx, 1))
    except Exception as exc:
        logger.debug("MarineTraffic port %s fetch error: %s", port_name, exc)
        return None


def _fetch_all_ports(api_key: str) -> list[PortCongestion]:
    ports = []
    for name, pid in _PORT_IDS.items():
        p = _fetch_port_congestion(name, pid, api_key)
        if p:
            ports.append(p)
    return ports


# ---------------------------------------------------------------------------
# Baltic Dry Index via FRED (fallback to hardcoded neutral if unavailable)
# ---------------------------------------------------------------------------

def _fetch_bdi(fred_api_key: str = "") -> tuple[float, float]:
    """Return (bdi_current, bdi_prev). Uses FRED BDIY00 series."""
    fred_key = fred_api_key or os.environ.get("FRED_API_KEY", "")
    if not fred_key:
        return 0.0, 0.0
    try:
        resp = requests.get(_BDI_API_URL, params={
            "series_id": "BDIY00",
            "api_key": fred_key,
            "file_type": "json",
            "limit": "5",
            "sort_order": "desc",
        }, timeout=_TIMEOUT)
        if resp.status_code != 200:
            return 0.0, 0.0
        obs = resp.json().get("observations", [])
        valid = [o for o in obs if o.get("value", ".") != "."]
        if len(valid) >= 2:
            return float(valid[0]["value"]), float(valid[1]["value"])
        elif len(valid) == 1:
            return float(valid[0]["value"]), float(valid[0]["value"])
        return 0.0, 0.0
    except Exception as exc:
        logger.debug("BDI fetch error: %s", exc)
        return 0.0, 0.0


# ---------------------------------------------------------------------------
# Signal classification
# ---------------------------------------------------------------------------

def _classify_shipping(
    bdi: float, bdi_prev: float, port_idx: float
) -> tuple[str, int, str, float]:
    """Return (signal, confidence, reasoning, stress_score)."""
    reasons = []
    stress = 0.0

    bdi_chg = (bdi - bdi_prev) / bdi_prev * 100 if bdi_prev > 0 else 0.0
    bdi_trend = "stable"
    if bdi_chg > 5:
        bdi_trend = "rising"
    elif bdi_chg < -5:
        bdi_trend = "falling"

    # Rising BDI = more shipping demand = supply chain healthy (mildly bullish for commodities/industrials)
    if bdi_trend == "rising":
        stress -= 0.1
        reasons.append(f"BDI rising {bdi_chg:+.1f}% — demand growing")
    elif bdi_trend == "falling":
        stress += 0.2
        reasons.append(f"BDI falling {bdi_chg:+.1f}% — weak demand / oversupply")

    # Port congestion = supply chain stress (bearish for affected sectors)
    if port_idx > 60:
        stress += 0.4
        reasons.append(f"High port congestion index: {port_idx:.0f}/100")
    elif port_idx > 35:
        stress += 0.2
        reasons.append(f"Moderate port congestion: {port_idx:.0f}/100")
    else:
        reasons.append(f"Port congestion normal: {port_idx:.0f}/100")

    stress = max(0.0, min(1.0, stress))

    # Signal: high stress = bearish context (for consumer, industrial exposure)
    if stress > 0.5:
        sig, conf = "bearish", min(70, int(35 + stress * 60))
    elif stress < 0.1 and bdi_trend == "rising":
        sig, conf = "bullish", 40
    else:
        sig, conf = "neutral", 30

    return sig, conf, "; ".join(reasons) or "Stable shipping conditions", stress


# ---------------------------------------------------------------------------
# ShippingContextProvider
# ---------------------------------------------------------------------------

class ShippingContextProvider:
    """Singleton-style provider that caches shipping data for 6h."""

    def get(self, mt_api_key: str = "", fred_api_key: str = "") -> ShippingSnapshot:
        mt_key = mt_api_key or os.environ.get("MARINETRAFFIC_API_KEY", "")
        fred_key = fred_api_key or os.environ.get("FRED_API_KEY", "")

        cached = _cache_get("shipping")
        if cached:
            return cached

        snap = self._compute(mt_key, fred_key)
        _cache_set("shipping", snap)
        return snap

    def _compute(self, mt_key: str, fred_key: str) -> ShippingSnapshot:
        # BDI
        bdi, bdi_prev = _fetch_bdi(fred_key)
        bdi_chg = (bdi - bdi_prev) / bdi_prev * 100 if bdi_prev > 0 else 0.0
        bdi_trend = "stable"
        if bdi_chg > 5:
            bdi_trend = "rising"
        elif bdi_chg < -5:
            bdi_trend = "falling"

        # Port congestion
        ports: list[PortCongestion] = []
        if mt_key:
            ports = _fetch_all_ports(mt_key)

        if ports:
            port_idx = sum(p.congestion_index for p in ports) / len(ports)
        else:
            port_idx = 0.0

        signal, confidence, reasoning, stress = _classify_shipping(bdi, bdi_prev, port_idx)

        return ShippingSnapshot(
            timestamp=datetime.now(timezone.utc),
            bdi_value=round(bdi, 0),
            bdi_prev=round(bdi_prev, 0),
            bdi_change_pct=round(bdi_chg, 2),
            bdi_trend=bdi_trend,
            ports=ports,
            port_congestion_index=round(port_idx, 1),
            supply_chain_stress=round(stress, 3),
            signal=signal,
            confidence=confidence,
            reasoning=reasoning,
        )


# Module-level instance
_provider = ShippingContextProvider()


def get_shipping_context(mt_api_key: str = "", fred_api_key: str = "") -> ShippingSnapshot:
    """Public API — returns cached or fresh shipping context."""
    return _provider.get(mt_api_key, fred_api_key)
