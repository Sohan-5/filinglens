"""Eval metrics. Pure functions so they are unit-tested."""

from __future__ import annotations

import re

import numpy as np


def group_recall_at_k(retrieved: list[str], gold_groups: list[list[str]], k: int) -> float:
    """Fraction of gold groups with at least one passage in the top k. A single-fact question has one
    group (any chunk that states the figure counts); a comparison has one group per side."""
    if not gold_groups:
        return float("nan")
    top = set(retrieved[:k])
    return sum(1 for g in gold_groups if top & set(g)) / len(gold_groups)


def reciprocal_rank(retrieved: list[str], gold_groups: list[list[str]]) -> float:
    gold = {c for g in gold_groups for c in g}
    for r, cid in enumerate(retrieved, 1):
        if cid in gold:
            return 1.0 / r
    return 0.0


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace("$", ""))


def answer_correct(answer: str, accept: list[str], reference: str = "") -> bool:
    """True if any accepted value (a figure as printed, or a company name) appears in the answer."""
    a = _norm(answer)
    keys = list(accept) + ([reference] if reference and not reference.startswith(("$", "REFUSE")) else [])
    return any(_norm(k) in a for k in keys if k)


def citation_gold_precision(cited: list[str], gold_groups: list[list[str]]) -> float:
    if not cited:
        return float("nan")
    gold = {c for g in gold_groups for c in g}
    return sum(1 for c in cited if c in gold) / len(cited)


def pct(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q)) if xs else float("nan")


def mean(xs) -> float:
    xs = [x for x in xs if x == x]  # drop NaN
    return float(sum(xs) / len(xs)) if xs else float("nan")
