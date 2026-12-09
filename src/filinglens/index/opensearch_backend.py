"""OpenSearch backend (optional): BM25 on a text field + HNSW k-NN on a dense vector field.

Run it locally for free with `docker compose --profile opensearch up`. Results are fused client-side
with the same RRF as the local backend, so ablations are comparable across backends.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .store import EmbedPassages, EmbedQuery, _index_text

INDEX = "filinglens-chunks"


class OpenSearchIndex:
    def __init__(self, url: str, chunks: list[dict], embed_query: EmbedQuery, index: str = INDEX):
        from opensearchpy import OpenSearch  # optional dependency: pip install .[opensearch]

        self.client = OpenSearch(hosts=[url], timeout=30)
        self.index = index
        self.chunks = chunks
        self._by_id = {c["chunk_id"]: i for i, c in enumerate(chunks)}
        self._embed_query = embed_query

    def create(self, embed_passages: EmbedPassages, dim: int, batch: int = 256) -> None:
        from opensearchpy import helpers

        if self.client.indices.exists(index=self.index):
            self.client.indices.delete(index=self.index)
        self.client.indices.create(index=self.index, body={
            "settings": {"index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0}},
            "mappings": {"properties": {
                "chunk_id": {"type": "keyword"}, "ticker": {"type": "keyword"},
                "fiscal_year": {"type": "integer"}, "text": {"type": "text", "analyzer": "english"},
                "vec": {"type": "knn_vector", "dimension": dim,
                        "method": {"name": "hnsw", "space_type": "cosinesimil", "engine": "lucene"}},
            }},
        })
        for start in range(0, len(self.chunks), batch):
            part = self.chunks[start:start + batch]
            vecs = embed_passages([_index_text(c) for c in part])
            helpers.bulk(self.client, (
                {"_index": self.index, "_id": c["chunk_id"], "chunk_id": c["chunk_id"], "ticker": c["ticker"],
                 "fiscal_year": int(c["fiscal_year"]), "text": _index_text(c), "vec": v.tolist()}
                for c, v in zip(part, vecs, strict=True)
            ))
        self.client.indices.refresh(index=self.index)

    def _filters(self, tickers: Iterable[str] | None, years: Iterable[int] | None) -> list[dict]:
        f = []
        if tickers:
            f.append({"terms": {"ticker": list(tickers)}})
        if years:
            f.append({"terms": {"fiscal_year": list(years)}})
        return f

    def _run(self, body: dict) -> list[tuple[int, float]]:
        res = self.client.search(index=self.index, body=body)
        return [(self._by_id[h["_source"]["chunk_id"]], float(h["_score"])) for h in res["hits"]["hits"]
                if h["_source"]["chunk_id"] in self._by_id]

    def bm25(self, query: str, n: int, tickers=None, years=None) -> list[tuple[int, float]]:
        return self._run({"size": n, "_source": ["chunk_id"], "query": {"bool": {
            "must": [{"match": {"text": query}}], "filter": self._filters(tickers, years)}}})

    def dense(self, query: str, n: int, tickers=None, years=None) -> list[tuple[int, float]]:
        q: np.ndarray = self._embed_query(query)
        knn = {"vec": {"vector": q.tolist(), "k": n}}
        filt = self._filters(tickers, years)
        if filt:
            knn["vec"]["filter"] = {"bool": {"filter": filt}}
        return self._run({"size": n, "_source": ["chunk_id"], "query": {"knn": knn}})

    def get(self, chunk_id: str) -> dict | None:
        i = self._by_id.get(chunk_id)
        return None if i is None else self.chunks[i]
