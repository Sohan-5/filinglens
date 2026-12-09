"""Search index: BM25 + dense vectors over the chunk corpus, with metadata filters.

`LocalIndex` keeps everything in process (numpy) and is the default: no server, $0, fast enough for
tens of thousands of chunks. `OpenSearchIndex` (opensearch_backend.py) implements the same interface
against an OpenSearch cluster for larger corpora.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from .bm25 import BM25Index

EmbedPassages = Callable[[list[str]], np.ndarray]
EmbedQuery = Callable[[str], np.ndarray]


class SearchIndex(Protocol):
    chunks: list[dict]

    def bm25(self, query: str, n: int, tickers=None, years=None) -> list[tuple[int, float]]: ...
    def dense(self, query: str, n: int, tickers=None, years=None) -> list[tuple[int, float]]: ...
    def get(self, chunk_id: str) -> dict | None: ...


def corpus_fingerprint(chunks: list[dict]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c["chunk_id"].encode())
        h.update(hashlib.sha1(c["text"].encode()).digest())
    return h.hexdigest()[:16]


class LocalIndex:
    def __init__(self, chunks: list[dict], bm25: BM25Index, vectors: np.ndarray, embed_query: EmbedQuery):
        self.chunks = chunks
        self._bm25 = bm25
        self._vec = vectors
        self._embed_query = embed_query
        self._by_id = {c["chunk_id"]: i for i, c in enumerate(chunks)}
        self._tick = np.asarray([c["ticker"] for c in chunks])
        self._year = np.asarray([int(c["fiscal_year"]) for c in chunks])

    # ------------------------------------------------------------------------------------------------
    @classmethod
    def build(cls, chunks: list[dict], embed_passages: EmbedPassages, embed_query: EmbedQuery) -> LocalIndex:
        texts = [_index_text(c) for c in chunks]
        return cls(chunks, BM25Index().fit(texts), embed_passages(texts), embed_query)

    def save(self, d: Path, model: str) -> None:
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self._vec.astype(np.float16))
        with gzip.open(d / "bm25.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(self._bm25.to_state(), fh)
        (d / "manifest.json").write_text(json.dumps({
            "fingerprint": corpus_fingerprint(self.chunks), "model": model, "n": len(self.chunks)}, indent=2))

    @classmethod
    def load(cls, d: Path, chunks: list[dict], model: str, embed_query: EmbedQuery) -> LocalIndex | None:
        """Load a saved index if it matches the corpus and model, else None (caller rebuilds)."""
        try:
            man = json.loads((d / "manifest.json").read_text())
        except FileNotFoundError:
            return None
        if man.get("fingerprint") != corpus_fingerprint(chunks) or man.get("model") != model:
            return None
        vec = np.load(d / "vectors.npy").astype(np.float32)
        with gzip.open(d / "bm25.json.gz", "rt", encoding="utf-8") as fh:
            bm = BM25Index.from_state(json.load(fh))
        return cls(chunks, bm, vec, embed_query)

    # ------------------------------------------------------------------------------------------------
    def _mask(self, tickers, years) -> np.ndarray | None:
        m = None
        if tickers:
            m = np.isin(self._tick, list(tickers))
        if years:
            ym = np.isin(self._year, list(years))
            m = ym if m is None else (m & ym)
        return m

    @staticmethod
    def _top(scores: np.ndarray, n: int, mask) -> list[tuple[int, float]]:
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        n = min(n, int(np.isfinite(scores).sum()))
        if n <= 0:
            return []
        idx = np.argpartition(-scores, n - 1)[:n]
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        return [(int(i), float(scores[i])) for i in idx if scores[i] > -np.inf]

    def bm25(self, query: str, n: int, tickers=None, years=None) -> list[tuple[int, float]]:
        s = self._bm25.scores(query)
        hits = self._top(s, n, self._mask(tickers, years))
        return [(i, sc) for i, sc in hits if sc > 0]

    def dense(self, query: str, n: int, tickers=None, years=None) -> list[tuple[int, float]]:
        q = self._embed_query(query)
        return self._top(self._vec @ q, n, self._mask(tickers, years))

    def get(self, chunk_id: str) -> dict | None:
        i = self._by_id.get(chunk_id)
        return None if i is None else self.chunks[i]


def _index_text(c: dict) -> str:
    """What gets indexed: the passage plus a short metadata header so 'Apple 2025 risk factors' matches."""
    return f"{c['company']} ({c['ticker']}) {c['form']} fiscal {c['fiscal_year']} {c['section_title']}. {c['text']}"
