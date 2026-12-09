"""MCP server exposing FilingLens retrieval as tools (stdio transport).

Any MCP client (Claude Desktop, Claude Code, an agent framework) can call:
  search_filings(query, ticker?, k?, mode?)  -> ranked passages with ids
  fetch_passage(chunk_id)                    -> one passage with its metadata
  list_companies()                           -> companies in the corpus
  ask(question)                              -> citation-verified answer (runs the full guarded pipeline)

Run:  filinglens mcp     (or: python -m filinglens.mcp_server)
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from .companies import COMPANIES
from .guardrails import check_question
from .ratelimit import TokenBucket

mcp = FastMCP("filinglens")
_bucket = TokenBucket(rate=2.0, burst=10)  # tool calls are rate-limited too


def _answerer():
    from .runtime import get_answerer

    return get_answerer()


def _throttle() -> None:
    d = _bucket.try_take()
    if not d.allowed:
        raise RuntimeError(f"rate limit exceeded; retry in {d.retry_after_s:.1f}s")


@mcp.tool()
def search_filings(query: str, ticker: str | None = None, k: int = 6, mode: str = "hybrid_rerank") -> list[dict]:
    """Search SEC 10-K passages. Returns passages with chunk_id, company, fiscal_year, section, page, text."""
    _throttle()
    g = check_question(query)
    if g.action == "block":
        raise ValueError(g.message)
    k = max(1, min(int(k), 20))
    hits = _answerer().deps.retriever.search(g.sanitized or query, k=k, mode=mode,
                                             tickers=[ticker.upper()] if ticker else None)
    return [{"chunk_id": h.chunk_id, "score": round(h.score, 4), "company": h.chunk["company"],
             "fiscal_year": h.chunk["fiscal_year"], "section": h.chunk["section_title"], "page": h.chunk["page"],
             "text": h.chunk["text"]} for h in hits]


@mcp.tool()
def fetch_passage(chunk_id: str) -> dict:
    """Fetch one passage by chunk_id, including its EDGAR source URL."""
    _throttle()
    c = _answerer().deps.retriever.index.get(chunk_id)
    if c is None:
        raise ValueError(f"unknown chunk_id {chunk_id}")
    return c


@mcp.tool()
def list_companies() -> list[dict]:
    """Companies whose filings are indexed."""
    return [{"ticker": c.ticker, "name": c.name, "sector": c.sector} for c in COMPANIES]


@mcp.tool()
def ask(question: str) -> dict:
    """Answer a question from the filings with verified citations, or refuse if unsupported."""
    _throttle()
    r = _answerer().ask(question)
    return {k: r[k] for k in ("status", "answer", "sentences", "citations", "disclaimer")}


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
