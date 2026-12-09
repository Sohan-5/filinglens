"""Local, free embedding and reranking models (ONNX via fastembed; no GPU, no API key)."""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

_CACHE = os.environ.get("FASTEMBED_CACHE_PATH") or os.path.join(os.path.expanduser("~"), ".cache", "fastembed")


@lru_cache(maxsize=2)
def _embedder(model: str):
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=model, cache_dir=_CACHE)


@lru_cache(maxsize=2)
def _reranker(model: str):
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=model, cache_dir=_CACHE)


def embed_passages(texts: list[str], model: str, batch_size: int = 64) -> np.ndarray:
    vecs = np.asarray(list(_embedder(model).passage_embed(texts, batch_size=batch_size)), dtype=np.float32)
    return _normalise(vecs)


def embed_query(text: str, model: str) -> np.ndarray:
    v = np.asarray(list(_embedder(model).query_embed([text]))[0], dtype=np.float32)
    return _normalise(v[None, :])[0]


def rerank_scores(query: str, texts: list[str], model: str) -> np.ndarray:
    if not texts:
        return np.zeros(0, dtype=np.float32)
    return np.asarray(list(_reranker(model).rerank(query, texts, batch_size=32)), dtype=np.float32)


def _normalise(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)
