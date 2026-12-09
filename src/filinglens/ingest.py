"""Local ingestion: EDGAR -> parsed sections -> chunks (gzipped JSONL).

The Databricks job in pipelines/databricks reuses `parse_filing` so both paths produce the same chunks.
"""

from __future__ import annotations

import gzip
import json
import logging
from collections.abc import Iterable, Iterator
from pathlib import Path

from .companies import COMPANIES, Company
from .parsing import PAGE_BREAK, chunk_spans_fast, html_to_text, split_sections

log = logging.getLogger(__name__)

# Sections that carry answerable content; exhibits, signatures and boilerplate items are skipped.
KEEP_SECTIONS = {"item1", "item1a", "item1c", "item2", "item3", "item5", "item7", "item7a", "item8", "item9a"}


def parse_filing(html: bytes | str, meta: dict, chunk_words: int, overlap: int) -> list[dict]:
    """Parse one filing into chunk records. `meta` needs ticker, cik, company, form, fiscal_year,
    filing_date, accession, url."""
    text = html_to_text(html)
    records: list[dict] = []
    form_slug = meta["form"].replace("-", "")
    for sec in split_sections(text):
        if sec.key not in KEEP_SECTIONS:
            continue
        for n, (s, e) in enumerate(chunk_spans_fast(sec.text, chunk_words, overlap)):
            raw = sec.text[s:e]
            page = sec.start_page + sec.text.count(PAGE_BREAK, 0, s)
            body = " ".join(raw.replace(PAGE_BREAK, " ").split())
            if len(body.split()) < 12:
                continue
            records.append({
                "chunk_id": f"{meta['ticker']}-{form_slug}-{meta['fiscal_year']}-{sec.key}-{n:04d}",
                "ticker": meta["ticker"],
                "company": meta["company"],
                "cik": meta["cik"],
                "form": meta["form"],
                "fiscal_year": meta["fiscal_year"],
                "filing_date": meta["filing_date"],
                "accession": meta["accession"],
                "section": sec.key,
                "section_title": sec.title,
                "page": page,
                "url": meta["url"],
                "text": body,
            })
    return records


def iter_filings(client, companies: Iterable[Company], forms: tuple[str, ...], per_company: int) -> Iterator[tuple[bytes, dict]]:
    for c in companies:
        for f in client.recent_filings(c.cik, forms=forms, limit=per_company):
            html = client.filing_document(c.cik, f["accession"], f["document"])
            acc = f["accession"].replace("-", "")
            yield html, {
                "ticker": c.ticker,
                "cik": c.cik,
                "company": c.name,
                "form": f["form"],
                "fiscal_year": int(f["report_date"][:4]),
                "filing_date": f["filing_date"],
                "accession": f["accession"],
                "url": f"https://www.sec.gov/Archives/edgar/data/{c.cik}/{acc}/{f['document']}",
            }


def write_chunks(records: Iterable[dict], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_chunks(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run_ingest(settings, forms: tuple[str, ...] = ("10-K",), per_company: int = 2, tickers: list[str] | None = None) -> int:
    from .edgar.client import EdgarClient

    client = EdgarClient(settings.sec_user_agent, settings.data_dir / "raw", max_rps=settings.sec_max_rps)
    companies = [c for c in COMPANIES if not tickers or c.ticker in tickers]
    all_records: list[dict] = []
    for html, meta in iter_filings(client, companies, forms, per_company):
        recs = parse_filing(html, meta, settings.chunk_words, settings.chunk_overlap)
        log.info("parsed %s %s FY%s -> %d chunks", meta["ticker"], meta["form"], meta["fiscal_year"], len(recs))
        print(f"{meta['ticker']:6} {meta['form']} FY{meta['fiscal_year']}: {len(recs)} chunks")
        all_records.extend(recs)
    return write_chunks(all_records, settings.corpus_path)
