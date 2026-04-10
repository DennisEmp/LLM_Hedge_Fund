"""Web Traffic Data — Gap 4C.

Fetches SimilarWeb monthly engagement metrics for a given domain.
Maps stock tickers to company domains via a lightweight lookup.
Provides: visits, bounce_rate, pages_per_visit, avg_visit_duration,
          traffic_trend (MoM %), engagement_score, and signal.

SimilarWeb updates monthly — this module caches results for 24h to
avoid redundant API calls (TTL cache, in-memory).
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

_API_BASE = "https://api.similarweb.com/v1"
_CACHE_TTL = 86_400   # 24 hours (monthly data doesn't change intraday)
_REQUEST_TIMEOUT = 15


# ---------------------------------------------------------------------------
# Ticker → domain mapping (extend as needed)
# ---------------------------------------------------------------------------

_TICKER_DOMAIN: dict[str, str] = {
    "AAPL":  "apple.com",
    "MSFT":  "microsoft.com",
    "GOOGL": "google.com",
    "GOOG":  "google.com",
    "AMZN":  "amazon.com",
    "META":  "facebook.com",
    "NFLX":  "netflix.com",
    "TSLA":  "tesla.com",
    "NVDA":  "nvidia.com",
    "PYPL":  "paypal.com",
    "SHOP":  "shopify.com",
    "UBER":  "uber.com",
    "LYFT":  "lyft.com",
    "SNAP":  "snapchat.com",
    "PINS":  "pinterest.com",
    "SPOT":  "spotify.com",
    "ABNB":  "airbnb.com",
    "DASH":  "doordash.com",
    "COIN":  "coinbase.com",
    "SQ":    "squareup.com",
    "TWLO":  "twilio.com",
    "ZM":    "zoom.us",
    "CRM":   "salesforce.com",
    "ADBE":  "adobe.com",
    "ORCL":  "oracle.com",
    "IBM":   "ibm.com",
    "INTC":  "intel.com",
    "AMD":   "amd.com",
    "QCOM":  "qualcomm.com",
    "WMT":   "walmart.com",
    "TGT":   "target.com",
    "COST":  "costco.com",
    "HD":    "homedepot.com",
    "LOW":   "lowes.com",
    "MCD":   "mcdonalds.com",
    "SBUX":  "starbucks.com",
    "NKE":   "nike.com",
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class WebTrafficSnapshot:
    ticker: str
    domain: str
    period: str            # e.g. "2026-03"
    # Core metrics
    visits: int            # total monthly visits
    bounce_rate: float     # 0-1
    pages_per_visit: float
    avg_visit_duration_sec: float
    # Trends (month-over-month %)
    visits_mom_pct: float
    unique_visitors_mom_pct: float
    # Derived
    engagement_score: float  # 0-100
    signal: str              # "bullish" | "bearish" | "neutral"
    confidence: int
    reasoning: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# In-memory TTL cache
# ---------------------------------------------------------------------------

_cache: dict[str, tuple[float, WebTrafficSnapshot]] = {}


def _cache_get(ticker: str) -> Optional[WebTrafficSnapshot]:
    entry = _cache.get(ticker)
    if entry and time.monotonic() - entry[0] < _CACHE_TTL:
        return entry[1]
    return None


def _cache_set(ticker: str, snap: WebTrafficSnapshot) -> None:
    _cache[ticker] = (time.monotonic(), snap)


# ---------------------------------------------------------------------------
# SimilarWeb API call
# ---------------------------------------------------------------------------

def _fetch_similarweb(domain: str, api_key: str) -> dict:
    """Fetch total-traffic and engagement metrics from SimilarWeb API."""
    try:
        # Total traffic
        url = f"{_API_BASE}/website/{domain}/total-traffic-and-engagement/visits"
        params = {
            "api_key": api_key,
            "start_date": _last_month_str(),
            "end_date": _last_month_str(),
            "country": "world",
            "granularity": "monthly",
            "main_domain_only": "true",
        }
        resp = requests.get(url, params=params, timeout=_REQUEST_TIMEOUT)
        if resp.status_code != 200:
            logger.warning("SimilarWeb API error %d for %s", resp.status_code, domain)
            return {}

        data = resp.json()
        visits_data = data.get("visits", [{}])
        current_visits = int(visits_data[-1].get("visits", 0)) if visits_data else 0
        prev_visits = int(visits_data[-2].get("visits", current_visits)) if len(visits_data) > 1 else current_visits
        visits_mom_pct = (current_visits - prev_visits) / prev_visits * 100 if prev_visits > 0 else 0.0

        # Engagement
        eng_url = f"{_API_BASE}/website/{domain}/total-traffic-and-engagement/engagement"
        eng_resp = requests.get(eng_url, params=params, timeout=_REQUEST_TIMEOUT)
        eng = {}
        if eng_resp.status_code == 200:
            eng = eng_resp.json()

        bounce = float(eng.get("bounce_rate", 0.5))
        pages = float(eng.get("pages_per_visit", 3.0))
        duration = float(eng.get("avg_visit_duration", 180))

        # Unique visitors (for MoM)
        uv_url = f"{_API_BASE}/website/{domain}/unique-visitors/desktop_unique_visitors"
        uv_resp = requests.get(uv_url, params=params, timeout=_REQUEST_TIMEOUT)
        uv_mom = 0.0
        if uv_resp.status_code == 200:
            uv_data = uv_resp.json().get("unique_visitors", [{}])
            cur_uv = float(uv_data[-1].get("unique_visitors", 0)) if uv_data else 0
            prev_uv = float(uv_data[-2].get("unique_visitors", cur_uv)) if len(uv_data) > 1 else cur_uv
            uv_mom = (cur_uv - prev_uv) / prev_uv * 100 if prev_uv > 0 else 0.0

        return {
            "visits": current_visits,
            "visits_mom_pct": round(visits_mom_pct, 2),
            "bounce_rate": round(bounce, 4),
            "pages_per_visit": round(pages, 2),
            "avg_visit_duration_sec": round(duration, 0),
            "uv_mom_pct": round(uv_mom, 2),
        }

    except Exception as exc:
        logger.warning("SimilarWeb fetch failed for %s: %s", domain, exc)
        return {}


def _last_month_str() -> str:
    """Return 'YYYY-MM' for last month."""
    now = datetime.now()
    month = now.month - 1 or 12
    year = now.year if now.month > 1 else now.year - 1
    return f"{year}-{month:02d}"


# ---------------------------------------------------------------------------
# Engagement score + signal
# ---------------------------------------------------------------------------

def _compute_engagement(bounce: float, pages: float, duration_sec: float) -> float:
    """Compute 0-100 engagement score. Lower bounce + more pages + longer = better."""
    score = 0.0
    score += max(0.0, (1.0 - bounce)) * 35       # bounce 0% = 35 pts
    score += min(pages / 10.0, 1.0) * 35         # 10+ pages/visit = 35 pts
    score += min(duration_sec / 600.0, 1.0) * 30  # 10min = 30 pts
    return round(score, 1)


def _classify_traffic(
    visits: int, visits_mom: float, uv_mom: float, engagement: float
) -> tuple[str, int, str]:
    reasons: list[str] = []
    score = 0.0

    if visits_mom > 10:
        score += 0.4
        reasons.append(f"Visits +{visits_mom:.1f}% MoM")
    elif visits_mom > 3:
        score += 0.2
        reasons.append(f"Visits +{visits_mom:.1f}% MoM (moderate)")
    elif visits_mom < -10:
        score -= 0.4
        reasons.append(f"Visits {visits_mom:.1f}% MoM (declining)")
    elif visits_mom < -3:
        score -= 0.2
        reasons.append(f"Visits {visits_mom:.1f}% MoM (slight decline)")

    if uv_mom > 5:
        score += 0.2
        reasons.append(f"Unique visitors +{uv_mom:.1f}% MoM")
    elif uv_mom < -5:
        score -= 0.2
        reasons.append(f"Unique visitors {uv_mom:.1f}% MoM")

    if engagement > 65:
        score += 0.2
        reasons.append(f"High engagement score: {engagement:.0f}/100")
    elif engagement < 35:
        score -= 0.1
        reasons.append(f"Low engagement score: {engagement:.0f}/100")

    score = max(-1.0, min(1.0, score))

    if score >= 0.2:
        return "bullish", min(75, int(40 + score * 70)), "; ".join(reasons)
    elif score <= -0.2:
        return "bearish", min(75, int(40 + abs(score) * 70)), "; ".join(reasons)
    return "neutral", 30, "; ".join(reasons) or "Stable web traffic"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_web_traffic(ticker: str, api_key: str = "") -> Optional[WebTrafficSnapshot]:
    """Fetch monthly web traffic data for the given ticker.

    Returns None if the ticker has no domain mapping or API call fails.
    """
    api_key = api_key or os.environ.get("SIMILARWEB_API_KEY", "")
    domain = _TICKER_DOMAIN.get(ticker.upper())
    if not domain:
        logger.debug("No domain mapping for ticker %s", ticker)
        return None

    cached = _cache_get(ticker)
    if cached:
        return cached

    if not api_key:
        logger.warning("SIMILARWEB_API_KEY not set — web traffic unavailable")
        return None

    raw = _fetch_similarweb(domain, api_key)
    if not raw:
        return None

    engagement = _compute_engagement(
        raw.get("bounce_rate", 0.5),
        raw.get("pages_per_visit", 3.0),
        raw.get("avg_visit_duration_sec", 180.0),
    )

    signal, confidence, reasoning = _classify_traffic(
        raw.get("visits", 0),
        raw.get("visits_mom_pct", 0.0),
        raw.get("uv_mom_pct", 0.0),
        engagement,
    )

    snap = WebTrafficSnapshot(
        ticker=ticker.upper(),
        domain=domain,
        period=_last_month_str(),
        visits=raw.get("visits", 0),
        bounce_rate=raw.get("bounce_rate", 0.0),
        pages_per_visit=raw.get("pages_per_visit", 0.0),
        avg_visit_duration_sec=raw.get("avg_visit_duration_sec", 0.0),
        visits_mom_pct=raw.get("visits_mom_pct", 0.0),
        unique_visitors_mom_pct=raw.get("uv_mom_pct", 0.0),
        engagement_score=engagement,
        signal=signal,
        confidence=confidence,
        reasoning=reasoning,
    )
    _cache_set(ticker, snap)
    return snap
