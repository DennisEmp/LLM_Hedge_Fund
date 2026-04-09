"""
SEC EDGAR alternative data tool.

Provides two data sources:
  1. Earnings call transcript analysis — fetches 8-K/10-Q filings from EDGAR
     full-text search and extracts structured sentiment/key-topics via Claude.
  2. Insider trading signals — Form 4 filings already handled by get_insider_trades()
     in api.py; this module provides EDGAR as a fallback/supplement.

EDGAR endpoints used:
  - Full-text search:  https://efts.sec.gov/LATEST/search-index?q=...&dateRange=custom
  - Filing index:      https://data.sec.gov/submissions/CIK{cik}.json
  - Document content:  https://www.sec.gov/Archives/edgar/data/{cik}/{path}

No API key required for EDGAR (it's public). Rate limit: 10 req/sec.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import requests

logger = logging.getLogger(__name__)

EDGAR_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
EDGAR_HEADERS = {
    "User-Agent": "ai-hedge-fund research@localhost",  # EDGAR requires a user-agent
    "Accept-Encoding": "gzip, deflate",
}
_RATE_LIMIT_SLEEP = 0.12   # ~8 requests/sec to stay under 10/sec limit


@dataclass
class EarningsTranscriptResult:
    ticker: str
    filing_date: str
    form_type: str          # 8-K, 10-Q, 10-K
    document_url: str
    raw_excerpt: str        # first 3000 chars of the earnings discussion section
    structured_analysis: Optional[dict] = None   # populated by Claude if requested

    def to_dict(self) -> dict:
        d = {
            "ticker": self.ticker,
            "filing_date": self.filing_date,
            "form_type": self.form_type,
            "excerpt_length": len(self.raw_excerpt),
        }
        if self.structured_analysis:
            d["analysis"] = self.structured_analysis
        return d


# ─── Public API ───────────────────────────────────────────────────────────────

def get_earnings_transcript(
    ticker: str,
    end_date: str,
    lookback_days: int = 90,
    analyze_with_llm: bool = True,
    anthropic_api_key: Optional[str] = None,
) -> Optional[EarningsTranscriptResult]:
    """
    Fetch the most recent earnings call related filing from EDGAR and optionally
    analyze it with Claude.

    Args:
        ticker: Ticker symbol.
        end_date: Latest date to search (YYYY-MM-DD).
        lookback_days: How far back to search.
        analyze_with_llm: If True, call Claude to extract structured analysis.
        anthropic_api_key: Override for Anthropic API key.

    Returns:
        EarningsTranscriptResult or None if no filing found.
    """
    from datetime import datetime, timedelta

    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    start_dt = end_dt - timedelta(days=lookback_days)
    start_str = start_dt.strftime("%Y-%m-%d")

    # Search for earnings call exhibits (8-K form type, exhibit 99.1 commonly)
    filing = _search_edgar_filing(ticker, start_str, end_date, form_types=["8-K", "10-Q"])
    if not filing:
        logger.info("No EDGAR earnings filing found for %s between %s and %s", ticker, start_str, end_date)
        return None

    # Fetch the filing text
    excerpt = _fetch_filing_excerpt(filing["document_url"])
    if not excerpt:
        return None

    result = EarningsTranscriptResult(
        ticker=ticker,
        filing_date=filing["filing_date"],
        form_type=filing["form_type"],
        document_url=filing["document_url"],
        raw_excerpt=excerpt,
    )

    if analyze_with_llm and excerpt:
        result.structured_analysis = _analyze_transcript_with_claude(
            ticker=ticker,
            excerpt=excerpt,
            filing_date=filing["filing_date"],
            api_key=anthropic_api_key,
        )

    return result


def get_insider_trades_edgar(
    ticker: str,
    end_date: str,
    lookback_days: int = 90,
    min_transaction_value: float = 50_000,
) -> list[dict]:
    """
    Fetch Form 4 insider trade filings directly from EDGAR as a fallback/supplement.

    Returns a list of dicts:
      {ticker, filer_name, relationship, transaction_date, shares, price_per_share,
       transaction_type, direct_or_indirect, total_value}
    """
    from datetime import datetime, timedelta

    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    start_dt = end_dt - timedelta(days=lookback_days)
    start_str = start_dt.strftime("%Y-%m-%d")

    cik = _get_cik(ticker)
    if not cik:
        return []

    filings = _get_form4_filings(cik, start_str, end_date)
    trades = []
    for f in filings[:20]:   # cap at 20 to avoid excessive requests
        parsed = _parse_form4_filing(f, ticker, min_transaction_value)
        if parsed:
            trades.extend(parsed)

    return trades


# ─── Internal helpers ─────────────────────────────────────────────────────────

def _search_edgar_filing(
    ticker: str,
    start_date: str,
    end_date: str,
    form_types: list[str],
) -> Optional[dict]:
    """Search EDGAR full-text search for the most recent filing of the given types."""
    params = {
        "q": f'"{ticker}" "earnings"',
        "dateRange": "custom",
        "startdt": start_date,
        "enddt": end_date,
        "forms": ",".join(form_types),
        "_source": "file_date,form_type,entity_name,file_num,period_of_report",
        "hits.hits._source": "file_date,form_type,entity_name",
        "hits.hits.total": "value",
    }

    try:
        time.sleep(_RATE_LIMIT_SLEEP)
        resp = requests.get(EDGAR_SEARCH_URL, params=params, headers=EDGAR_HEADERS, timeout=10)
        if resp.status_code != 200:
            logger.warning("EDGAR search returned %d for %s", resp.status_code, ticker)
            return None

        data = resp.json()
        hits = data.get("hits", {}).get("hits", [])
        if not hits:
            return None

        hit = hits[0]
        src = hit.get("_source", {})
        filing_url = hit.get("_id", "")

        return {
            "filing_date": src.get("file_date", ""),
            "form_type": src.get("form_type", ""),
            "document_url": f"https://www.sec.gov/Archives/edgar/data/{filing_url}",
            "entity_name": src.get("entity_name", ""),
        }

    except Exception as e:
        logger.warning("EDGAR search failed for %s: %s", ticker, e)
        return None


def _fetch_filing_excerpt(url: str, max_chars: int = 3000) -> Optional[str]:
    """Fetch a filing document and return a cleaned text excerpt."""
    try:
        time.sleep(_RATE_LIMIT_SLEEP)
        resp = requests.get(url, headers=EDGAR_HEADERS, timeout=15)
        if resp.status_code != 200:
            return None

        text = resp.text

        # Strip HTML tags
        text = re.sub(r"<[^>]+>", " ", text)
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # Try to find the relevant earnings section
        markers = [
            "management's discussion", "results of operations",
            "financial results", "earnings per share", "revenue",
        ]
        start = 0
        text_lower = text.lower()
        for marker in markers:
            pos = text_lower.find(marker)
            if pos != -1:
                start = max(0, pos - 200)
                break

        return text[start: start + max_chars]

    except Exception as e:
        logger.warning("Failed to fetch EDGAR document %s: %s", url, e)
        return None


def _get_cik(ticker: str) -> Optional[str]:
    """Look up the SEC CIK number for a ticker via the company_tickers.json endpoint."""
    try:
        time.sleep(_RATE_LIMIT_SLEEP)
        resp = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers=EDGAR_HEADERS,
            timeout=10,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        ticker_upper = ticker.upper()
        for entry in data.values():
            if entry.get("ticker", "").upper() == ticker_upper:
                return str(entry["cik_str"]).zfill(10)
        return None
    except Exception as e:
        logger.warning("CIK lookup failed for %s: %s", ticker, e)
        return None


def _get_form4_filings(cik: str, start_date: str, end_date: str) -> list[dict]:
    """Get recent Form 4 filings for a CIK from the EDGAR submissions endpoint."""
    try:
        time.sleep(_RATE_LIMIT_SLEEP)
        url = EDGAR_SUBMISSIONS_URL.format(cik=cik)
        resp = requests.get(url, headers=EDGAR_HEADERS, timeout=10)
        if resp.status_code != 200:
            return []

        data = resp.json()
        filings_data = data.get("filings", {}).get("recent", {})
        forms = filings_data.get("form", [])
        dates = filings_data.get("filingDate", [])
        accession_nums = filings_data.get("accessionNumber", [])

        result = []
        for form, date, accession in zip(forms, dates, accession_nums):
            if form == "4" and start_date <= date <= end_date:
                accession_clean = accession.replace("-", "")
                result.append({
                    "form": form,
                    "date": date,
                    "accession": accession,
                    "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession_clean}/{accession}-index.htm",
                })
        return result
    except Exception as e:
        logger.warning("Form 4 fetch failed for CIK %s: %s", cik, e)
        return []


def _parse_form4_filing(filing: dict, ticker: str, min_value: float) -> list[dict]:
    """Parse a Form 4 filing index page to extract transaction data."""
    # Simplified: return stub with URL for now — full XML parsing is complex
    # In production, fetch the XML document and parse non-derivative transaction tables
    return [{
        "ticker": ticker,
        "filing_date": filing.get("date", ""),
        "form_type": "4",
        "source": "EDGAR",
        "url": filing.get("url", ""),
        "note": "Fetch and parse XML for full detail",
    }]


def _analyze_transcript_with_claude(
    ticker: str,
    excerpt: str,
    filing_date: str,
    api_key: Optional[str],
) -> Optional[dict]:
    """Use Claude to extract structured analysis from an earnings transcript excerpt."""
    try:
        from anthropic import Anthropic
        import os

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            return None

        client = Anthropic(api_key=key)
        prompt = f"""Analyze this earnings filing excerpt for {ticker} (filed {filing_date}).

Extract the following in JSON format:
{{
  "revenue_trend": "growing|stable|declining",
  "earnings_surprise": "beat|met|missed|unknown",
  "guidance": "raised|maintained|lowered|none|unknown",
  "management_tone": "optimistic|neutral|cautious|defensive",
  "key_risks_mentioned": ["..."],
  "key_positives_mentioned": ["..."],
  "overall_sentiment": "positive|neutral|negative",
  "confidence": 0.0 to 1.0
}}

Excerpt:
{excerpt[:2000]}
"""
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",   # Use Haiku for cost efficiency on data extraction
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        import json
        return json.loads(raw)
    except Exception as e:
        logger.warning("Transcript analysis failed: %s", e)
        return None
