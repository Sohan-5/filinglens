"""Command line: filinglens <command>.

  ingest      download 10-K filings from EDGAR and write data/corpus/chunks.jsonl.gz
  index       build (or verify) the local search index
  ask         answer one question
  serve       run the API + web UI
  mcp         run the MCP server (stdio)
  eval        run the eval harness (retrieval ablation + answers + red team)
  gate        compare the latest eval run against evals/baselines/baseline.json (CI)
  build-evalset  generate the XBRL-grounded seed eval set
"""

from __future__ import annotations

import argparse
import json
import logging
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="filinglens")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest")
    pi.add_argument("--per-company", type=int, default=2)
    pi.add_argument("--forms", default="10-K")
    pi.add_argument("--tickers", default="")

    sub.add_parser("index")

    pa = sub.add_parser("ask")
    pa.add_argument("question")
    pa.add_argument("--mode", default=None)

    ps = sub.add_parser("serve")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8000)

    sub.add_parser("mcp")

    pe = sub.add_parser("eval")
    pe.add_argument("--modes", default="bm25,dense,hybrid,hybrid_rerank")
    pe.add_argument("--limit", type=int, default=0)
    pe.add_argument("--note", default="")
    pe.add_argument("--no-log", action="store_true")

    pg = sub.add_parser("gate")
    pg.add_argument("--update-baseline", action="store_true")

    pb = sub.add_parser("build-evalset")
    pb.add_argument("--out", default="evals/datasets/eval_set.jsonl")

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    from .config import get_settings

    s = get_settings()

    if a.cmd == "ingest":
        from .ingest import run_ingest

        n = run_ingest(s, tuple(a.forms.split(",")), a.per_company, [t for t in a.tickers.split(",") if t] or None)
        print(f"wrote {n} chunks to {s.corpus_path}")
    elif a.cmd == "index":
        from .runtime import load_index

        idx = load_index(s)
        print(f"index ready: {len(idx.chunks)} chunks")
    elif a.cmd == "ask":
        from .runtime import get_answerer

        print(json.dumps(get_answerer().ask(a.question, a.mode), indent=2))
    elif a.cmd == "serve":
        import uvicorn

        uvicorn.run("filinglens.api.app:app", host=a.host, port=a.port)
    elif a.cmd == "mcp":
        from .mcp_server import main as mcp_main

        mcp_main()
    elif a.cmd == "eval":
        from .evals.run import run_all

        run_all(s, a.modes.split(","), a.limit, a.note, log=not a.no_log)
    elif a.cmd == "gate":
        from .evals.gate import gate

        return gate(update=a.update_baseline)
    elif a.cmd == "build-evalset":
        from .evals.build_evalset import build

        build(s, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
