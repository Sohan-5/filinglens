"""Word-window chunker.

`chunk_spans` is the pure-Python baseline. If the Rust extension (`filinglens_chunker`, built from
rust/chunker with maturin) is installed, `chunk_spans_fast` uses it; both return identical spans,
which tests/test_chunker.py and the Rust CI job check.
"""

from __future__ import annotations

import re

_WS = re.compile(r"\S+")


def chunk_spans(text: str, max_words: int, overlap: int) -> list[tuple[int, int]]:
    """Return (start_char, end_char) spans covering `text` in windows of `max_words` whitespace
    tokens, consecutive windows sharing `overlap` tokens."""
    if max_words <= 0 or not 0 <= overlap < max_words:
        raise ValueError("need max_words > 0 and 0 <= overlap < max_words")
    words = [(m.start(), m.end()) for m in _WS.finditer(text)]
    if not words:
        return []
    step = max_words - overlap
    spans = []
    i = 0
    while True:
        j = min(i + max_words, len(words))
        spans.append((words[i][0], words[j - 1][1]))
        if j == len(words):
            break
        i += step
    return spans


try:  # optional Rust acceleration
    from filinglens_chunker import chunk_spans as _rust_chunk_spans  # type: ignore

    HAVE_RUST = True
except ImportError:  # pragma: no cover - depends on local build
    _rust_chunk_spans = None
    HAVE_RUST = False


def chunk_spans_fast(text: str, max_words: int, overlap: int) -> list[tuple[int, int]]:
    if _rust_chunk_spans is not None:
        if max_words <= 0 or not 0 <= overlap < max_words:
            raise ValueError("need max_words > 0 and 0 <= overlap < max_words")
        # Rust works in UTF-8 byte offsets on ASCII-normalised text; we only use it when the text is ASCII.
        if text.isascii():
            return [tuple(s) for s in _rust_chunk_spans(text, max_words, overlap)]
    return chunk_spans(text, max_words, overlap)
