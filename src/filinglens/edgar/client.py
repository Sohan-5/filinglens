"""SEC EDGAR client that follows the fair-access policy.

* Requires a descriptive User-Agent with a contact email (FILINGLENS_SEC_USER_AGENT).
* Client-side token bucket (default 5 req/s; SEC's ceiling is 10 req/s).
* Retries 429/5xx with exponential backoff, honouring Retry-After.
* Caches every response on disk, so re-running ingestion makes zero network calls.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path

import httpx

from ..ratelimit import TokenBucket

log = logging.getLogger(__name__)

_UA_RE = re.compile(r"\S+.*\s+\S+@\S+\.\S+")


class EdgarClient:
    def __init__(self, user_agent: str, cache_dir: Path, max_rps: float = 5.0, max_retries: int = 5,
                 transport: httpx.BaseTransport | None = None):
        user_agent = (user_agent or "").strip()
        if "@" in user_agent and " " not in user_agent:  # bare email -> add an app name
            user_agent = f"FilingLens/0.1 {user_agent}"
        if not _UA_RE.match(user_agent):
            raise ValueError(
                "SEC requires a User-Agent like 'Your Name you@example.com'. "
                "Set FILINGLENS_SEC_USER_AGENT in your environment or .env."
            )
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bucket = TokenBucket(rate=max_rps, burst=max(1, int(max_rps)))
        self.max_retries = max_retries
        self._http = httpx.Client(
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=60.0,
            follow_redirects=True,
            transport=transport,
        )

    def _cache_path(self, url: str) -> Path:
        h = hashlib.sha256(url.encode()).hexdigest()[:24]
        ext = ".json" if url.endswith(".json") else ".html"
        return self.cache_dir / f"{h}{ext}"

    def get_bytes(self, url: str) -> bytes:
        p = self._cache_path(url)
        if p.exists():
            return p.read_bytes()
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            self.bucket.acquire()
            r = self._http.get(url)
            if r.status_code == 200:
                p.write_bytes(r.content)
                return r.content
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                wait = float(r.headers.get("Retry-After", delay))
                log.warning("EDGAR %s on %s; retrying in %.1fs", r.status_code, url, wait)
                time.sleep(wait)
                delay = min(delay * 2, 60)
                continue
            r.raise_for_status()
        raise RuntimeError(f"unreachable: {url}")

    def get_json(self, url: str) -> dict:
        return json.loads(self.get_bytes(url))

    # --- endpoints ----------------------------------------------------------------------------------
    def submissions(self, cik: int) -> dict:
        return self.get_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")

    def company_facts(self, cik: int) -> dict:
        return self.get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")

    def filing_document(self, cik: int, accession: str, document: str) -> bytes:
        acc = accession.replace("-", "")
        return self.get_bytes(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{document}")

    def recent_filings(self, cik: int, forms: tuple[str, ...] = ("10-K",), limit: int = 2) -> list[dict]:
        """Most recent filings of the given forms, newest first."""
        rec = self.submissions(cik)["filings"]["recent"]
        out = []
        for i, form in enumerate(rec["form"]):
            if form in forms:
                out.append({
                    "form": form,
                    "accession": rec["accessionNumber"][i],
                    "filing_date": rec["filingDate"][i],
                    "report_date": rec["reportDate"][i],
                    "document": rec["primaryDocument"][i],
                })
                if len(out) >= limit:
                    break
        return out
