"""Hybrid retrieval: BM25 + dense, reciprocal rank fusion, cross-encoder rerank.

Modes (the ablation the eval harness compares):
  bm25           lexical only
  dense          embeddings only
  hybrid         RRF(bm25, dense)
  hybrid_rerank  RRF then cross-encoder over the top candidates
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..companies import detect_companies
from ..index.store import SearchIndex
from ..observability import span

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")
RerankFn = Callable[[str, list[str]], np.ndarray]


@dataclass
class QueryInfo:
    text: str
    tickers: list[str] = field(default_factory=list)
    years: list[int] = field(default_factory=list)


def parse_query(q: str) -> QueryInfo:
    years = sorted({int(y) for y in re.findall(r"\b((?:19[5-9]|20[0-4])\d)\b", q)})
    years += sorted({2000 + int(y) for y in re.findall(r"\bFY\s?'?(\d{2})\b", q, re.I)} - set(years))
    return QueryInfo(q, detect_companies(q), sorted(set(years)))


@dataclass
class Hit:
    chunk: dict
    score: float
    rank: int
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None

    @property
    def chunk_id(self) -> str:
        return self.chunk["chunk_id"]


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank_d)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for r, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + r)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Retriever:
    def __init__(self, index: SearchIndex, rerank: RerankFn | None, candidates: int = 40, rrf_k: int = 60,
                 rerank_top: int = 20):
        self.index = index
        self.rerank_fn = rerank
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.rerank_top = rerank_top

    def search(self, query: str, k: int = 6, mode: str = "hybrid_rerank", tickers: list[str] | None = None,
               years: list[int] | None = None) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        info = parse_query(query)
        tickers = tickers if tickers is not None else info.tickers
        # Years are a soft signal (a FY2025 10-K also reports FY2024): they shape the query, not a filter.
        n = self.candidates
        with span("retrieve", mode=mode, k=k, tickers=",".join(tickers or [])):
            bm = dn = []
            if mode in ("bm25", "hybrid", "hybrid_rerank"):
                with span("retrieve.bm25"):
                    bm = self.index.bm25(query, n, tickers=tickers, years=years)
            if mode in ("dense", "hybrid", "hybrid_rerank"):
                with span("retrieve.dense"):
                    dn = self.index.dense(query, n, tickers=tickers, years=years)
            bm_rank = {d: r for r, (d, _) in enumerate(bm, 1)}
            dn_rank = {d: r for r, (d, _) in enumerate(dn, 1)}

            if mode == "bm25":
                fused = bm
            elif mode == "dense":
                fused = dn
            else:
                with span("retrieve.rrf"):
                    fused = rrf([[d for d, _ in bm], [d for d, _ in dn]], self.rrf_k)

            hits = [Hit(self.index.chunks[d], s, 0, bm_rank.get(d), dn_rank.get(d)) for d, s in fused[:n]]
            if mode == "hybrid_rerank" and hits and self.rerank_fn is not None:
                # The open MS MARCO cross-encoder alone ranks financial tables worse than hybrid does
                # (see docs/RESULTS.md), so its order is fused with the hybrid order instead of replacing it.
                hits = hits[: self.rerank_top]
                with span("retrieve.rerank", candidates=len(hits)):
                    scores = self.rerank_fn(query, [_rerank_text(h.chunk) for h in hits])
                for h, s in zip(hits, scores, strict=True):
                    h.rerank_score = float(s)
                by_rerank = sorted(range(len(hits)), key=lambda i: -hits[i].rerank_score)
                fused2 = dict(rrf([list(range(len(hits))), by_rerank], self.rrf_k))
                for i, h in enumerate(hits):
                    h.score = fused2[i]
                hits.sort(key=lambda h: -h.score)
            for r, h in enumerate(hits, 1):
                h.rank = r
            return hits[:k]


def _rerank_text(c: dict) -> str:
    return f"{c['company']} {c['form']} fiscal {c['fiscal_year']}, {c['section_title']}: {c['text']}"
