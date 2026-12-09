"""Parity check + benchmark: Rust chunker vs the Python baseline on the real corpus.

Run after `maturin develop -m rust/chunker/Cargo.toml --release`:
    python rust/bench.py
Writes rust/BENCHMARK.md. Only quote the speedup from that file.
"""

from __future__ import annotations

import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from filinglens.ingest import read_chunks  # noqa: E402
from filinglens.parsing.chunker import chunk_spans  # noqa: E402

import filinglens_chunker  # noqa: E402


def main() -> None:
    chunks = read_chunks(ROOT / "data" / "corpus" / "chunks.jsonl.gz")
    # Rebuild long section-sized documents from consecutive chunks, ASCII only (the Rust contract).
    docs, cur, key = [], [], None
    for c in chunks:
        k = (c["ticker"], c["fiscal_year"], c["section"])
        if k != key and cur:
            docs.append(" ".join(cur))
            cur = []
        key = k
        cur.append(c["text"])
    docs.append(" ".join(cur))
    docs = [d.encode("ascii", "ignore").decode() for d in docs]
    words = sum(len(d.split()) for d in docs)

    for d in docs:  # parity first
        assert chunk_spans(d, 220, 40) == [tuple(x) for x in filinglens_chunker.chunk_spans(d, 220, 40)]

    def bench(fn, reps=7):
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            for d in docs:
                fn(d, 220, 40)
            ts.append(time.perf_counter() - t0)
        return statistics.median(ts)

    py = bench(chunk_spans)
    rs = bench(filinglens_chunker.chunk_spans)
    out = (
        "# Chunker benchmark\n\n"
        f"Input: {len(docs)} sections, {words:,} words from the indexed corpus. Window 220 words, overlap 40. "
        f"Median of 7 runs. Python {platform.python_version()} on {platform.machine()} ({platform.system()}).\n\n"
        "| Implementation | Seconds | Words/s |\n|---|---|---|\n"
        f"| Python baseline (regex) | {py:.4f} | {words / py:,.0f} |\n"
        f"| Rust (PyO3) | {rs:.4f} | {words / rs:,.0f} |\n\n"
        f"Speedup: **{py / rs:.1f}x**. Outputs identical on all {len(docs)} sections.\n"
    )
    (ROOT / "rust" / "BENCHMARK.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
