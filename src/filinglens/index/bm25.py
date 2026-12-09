"""Okapi BM25 over a sparse inverted index (numpy only)."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
STOPWORDS = frozenset(
    "a an and are as at be but by for from has have how in into is it its of on or that the their this to "
    "was were what when which who why will with did does do during than then there these those our we "
    "you your they them i me my".split()
)


def tokenize(text: str) -> list[str]:
    toks = []
    for t in _TOKEN.findall(text.lower()):
        t = t.replace(",", "")
        if t in STOPWORDS:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss") and not t[-2].isdigit():
            t = t[:-1]  # crude plural folding: segments -> segment
        toks.append(t)
    return toks


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.idf: dict[str, float] = {}
        self.doc_len = np.zeros(0, dtype=np.float32)
        self.avgdl = 0.0

    def fit(self, texts: list[str]) -> BM25Index:
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lens = []
        for i, t in enumerate(texts):
            tf = Counter(tokenize(t))
            lens.append(sum(tf.values()))
            for term, c in tf.items():
                postings[term].append((i, c))
        self.postings = dict(postings)
        self.doc_len = np.asarray(lens, dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if len(lens) else 0.0
        n = len(texts)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}
        return self

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.doc_len), dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))
        for term in set(tokenize(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            idx = np.fromiter((d for d, _ in plist), dtype=np.int64, count=len(plist))
            tf = np.fromiter((c for _, c in plist), dtype=np.float32, count=len(plist))
            s[idx] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[idx])
        return s

    # serialisation ---------------------------------------------------------------------------------
    def to_state(self) -> dict:
        return {"k1": self.k1, "b": self.b, "postings": self.postings, "doc_len": self.doc_len.tolist()}

    @classmethod
    def from_state(cls, st: dict) -> BM25Index:
        o = cls(st["k1"], st["b"])
        o.postings = {k: [tuple(x) for x in v] for k, v in st["postings"].items()}
        o.doc_len = np.asarray(st["doc_len"], dtype=np.float32)
        o.avgdl = float(o.doc_len.mean()) if len(o.doc_len) else 0.0
        n = len(o.doc_len)
        o.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in o.postings.items()}
        return o
