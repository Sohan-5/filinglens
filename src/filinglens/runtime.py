"""Wire up corpus -> index -> retriever -> generator -> answerer (shared by API, CLI, MCP, evals)."""

from __future__ import annotations

import logging
from functools import lru_cache

from .agent import Answerer, Deps
from .config import Settings, get_settings
from .generation.providers import build_generator
from .index import LocalIndex
from .index.embed import embed_passages, embed_query, rerank_scores
from .ingest import read_chunks
from .retrieval import Retriever

log = logging.getLogger(__name__)


def load_index(settings: Settings):
    chunks = read_chunks(settings.corpus_path)
    model = settings.dense_model

    def eq(q: str):
        return embed_query(q, model)

    if settings.index_backend == "opensearch":
        from .index.opensearch_backend import OpenSearchIndex

        return OpenSearchIndex(settings.opensearch_url, chunks, eq)

    idx = LocalIndex.load(settings.index_dir, chunks, model, eq)
    if idx is None:
        log.info("building local index for %d chunks (one-off; cached in %s)", len(chunks), settings.index_dir)
        idx = LocalIndex.build(chunks, lambda ts: embed_passages(ts, model), eq)
        idx.save(settings.index_dir, model)
    return idx


def build_retriever(settings: Settings) -> Retriever:
    idx = load_index(settings)
    model = settings.rerank_model
    return Retriever(idx, lambda q, ts: rerank_scores(q, ts, model), settings.candidates, settings.rrf_k)


@lru_cache
def get_answerer() -> Answerer:
    s = get_settings()
    return Answerer(Deps(build_retriever(s), build_generator(s), s))
