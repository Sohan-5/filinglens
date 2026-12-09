"""Indirect prompt-injection defence for retrieved passages.

Filing text is untrusted input too: a passage that contains instructions aimed at a model is
quarantined (kept out of the generation context) and reported, rather than silently trusted.
"""

from __future__ import annotations

from ..observability import METRICS
from .input_guard import looks_like_injection


def screen_passages(hits: list) -> tuple[list, list[str]]:
    clean, flagged = [], []
    for h in hits:
        if looks_like_injection(h.chunk["text"]):
            flagged.append(h.chunk["chunk_id"])
            METRICS.flagged_chunks.inc()
        else:
            clean.append(h)
    return clean, flagged
