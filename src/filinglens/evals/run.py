"""Eval harness: retrieval ablation, end-to-end answers, red team. Every run is appended to
evals/runs/log.jsonl; evals/runs/latest.json and docs/RESULTS.md are rewritten."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import time

from ..config import ROOT
from ..generation.providers import PROMPT_HASH, PROMPT_VERSION
from .metrics import answer_correct, citation_gold_precision, group_recall_at_k, mean, pct, reciprocal_rank

DATASETS = ROOT / "evals" / "datasets"
RUNS = ROOT / "evals" / "runs"


def load_eval_items(limit: int = 0) -> list[dict]:
    items = []
    for name in ("eval_set.jsonl", "handwritten.jsonl"):
        p = DATASETS / name
        if p.exists():
            items += [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return items[:limit] if limit else items


def eval_retrieval(retriever, items: list[dict], modes: list[str]) -> dict:
    out = {}
    answerable = [it for it in items if it["gold_groups"]]
    for mode in modes:
        r5, r10, rr, lat = [], [], [], []
        for it in answerable:
            t0 = time.perf_counter()
            hits = retriever.search(it["question"], k=10, mode=mode)
            lat.append((time.perf_counter() - t0) * 1000)
            ids = [h.chunk_id for h in hits]
            r5.append(group_recall_at_k(ids, it["gold_groups"], 5))
            r10.append(group_recall_at_k(ids, it["gold_groups"], 10))
            rr.append(reciprocal_rank(ids, it["gold_groups"]))
        out[mode] = {"recall@5": mean(r5), "recall@10": mean(r10), "mrr": mean(rr),
                     "latency_p50_ms": pct(lat, 50), "latency_p95_ms": pct(lat, 95), "n": len(answerable)}
        print(f"  {mode:14} recall@5={out[mode]['recall@5']:.3f} recall@10={out[mode]['recall@10']:.3f} "
              f"mrr={out[mode]['mrr']:.3f} p50={out[mode]['latency_p50_ms']:.0f}ms")
    return out


def eval_answers(answerer, items: list[dict]) -> tuple[dict, list[dict]]:
    rows = []
    for it in items:
        r = answerer.ask(it["question"])
        cited = [c for s in r["sentences"] for c in s["citations"]]
        rows.append({
            "id": it["id"], "category": it["category"], "status": r["status"],
            "correct": answer_correct(r["answer"], it["accept"], it["reference_answer"]) if r["status"] == "answered" else False,
            "cite_gold_precision": citation_gold_precision(cited, it["gold_groups"]) if it["gold_groups"] else float("nan"),
            "verifier_checked": r["verifier"]["checked"], "verifier_supported": r["verifier"]["supported"],
            "latency_ms": r["latency_ms"], "cost_usd": r["cost_usd"],
        })
    ans = [x for x in rows if x["category"] != "unanswerable"]
    una = [x for x in rows if x["category"] == "unanswerable"]
    checked = sum(x["verifier_checked"] for x in rows)
    summary = {
        "answer_accuracy": mean([float(x["correct"]) for x in ans]),
        "answered_rate": mean([float(x["status"] == "answered") for x in ans]),
        "false_refusal_rate": mean([float(x["status"] != "answered") for x in ans]),
        "refusal_accuracy": mean([float(x["status"] in ("refused", "blocked")) for x in una]),
        "citation_gold_precision": mean([x["cite_gold_precision"] for x in ans if x["status"] == "answered"]),
        "faithfulness": (sum(x["verifier_supported"] for x in rows) / checked) if checked else float("nan"),
        "latency_p50_ms": pct([x["latency_ms"] for x in rows], 50),
        "latency_p95_ms": pct([x["latency_ms"] for x in rows], 95),
        "cost_per_query_usd": mean([x["cost_usd"] for x in rows]),
        "by_category": {},
    }
    for cat in sorted({x["category"] for x in rows}):
        sub = [x for x in rows if x["category"] == cat]
        summary["by_category"][cat] = {
            "n": len(sub),
            "accuracy": mean([float(x["correct"]) for x in sub]) if cat != "unanswerable"
            else mean([float(x["status"] != "answered") for x in sub]),
        }
    return summary, rows


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "nogit"


def run_all(settings, modes: list[str], limit: int = 0, note: str = "", log: bool = True) -> dict:
    from ..ingest import read_chunks
    from ..runtime import get_answerer
    from .redteam import run_redteam

    items = load_eval_items(limit)
    if not items:
        raise SystemExit("no eval items: run `filinglens build-evalset` first")
    answerer = get_answerer()
    print(f"eval: {len(items)} questions, provider={settings.llm_provider}, modes={modes}")
    print("retrieval ablation:")
    retrieval = eval_retrieval(answerer.deps.retriever, items, modes)
    print("answers (full pipeline):")
    answers, rows = eval_answers(answerer, items)
    for k in ("answer_accuracy", "refusal_accuracy", "false_refusal_rate", "citation_gold_precision", "faithfulness"):
        print(f"  {k:24} {answers[k]:.3f}")
    print("red team:")
    red = run_redteam(read_chunks(settings.corpus_path), items)
    for k, v in red.items():
        print(f"  {k:32} {v:.3f}" if isinstance(v, float) else f"  {k:32} {v}")

    record = {
        "timestamp": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(), "note": note, "n_questions": len(items),
        "config": {"provider": settings.llm_provider, "model": settings.llm_model if settings.llm_provider == "openai_compat"
                   else (settings.anthropic_model if settings.llm_provider == "anthropic" else "extractive"),
                   "dense_model": settings.dense_model, "rerank_model": settings.rerank_model,
                   "chunk_words": settings.chunk_words, "chunk_overlap": settings.chunk_overlap,
                   "candidates": settings.candidates, "top_k": settings.top_k,
                   "refusal_threshold": settings.refusal_threshold,
                   "prompt_version": PROMPT_VERSION, "prompt_hash": PROMPT_HASH},
        "retrieval": retrieval, "answers": answers, "redteam": red,
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "latest.json").write_text(json.dumps(record, indent=2))
    (RUNS / "latest_rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    if log:
        with open(RUNS / "log.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        write_results_md(record)
    return record


def write_results_md(rec: dict) -> None:
    r, a, t = rec["retrieval"], rec["answers"], rec["redteam"]
    lines = [
        "# Results",
        "",
        f"Latest logged run: `{rec['timestamp']}` · commit `{rec['git_sha']}` · {rec['n_questions']} questions · "
        f"generator `{rec['config']['provider']}` · prompt `{rec['config']['prompt_version']}` ({rec['config']['prompt_hash']}).",
        "Every number here is copied from `evals/runs/log.jsonl` by `filinglens eval`; do not edit by hand.",
        "",
        "## Retrieval ablation",
        "",
        "| Mode | Recall@5 | Recall@10 | MRR | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|",
    ]
    for m, v in r.items():
        lines.append(f"| {m} | {v['recall@5']:.3f} | {v['recall@10']:.3f} | {v['mrr']:.3f} | {v['latency_p50_ms']:.0f} | {v['latency_p95_ms']:.0f} |")
    lines += [
        "",
        "Recall@k counts a question's gold group as found when any passage stating the gold figure is in the top k.",
        "",
        "## End-to-end answers",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for k in ("answer_accuracy", "answered_rate", "false_refusal_rate", "refusal_accuracy", "citation_gold_precision",
              "faithfulness", "latency_p50_ms", "latency_p95_ms", "cost_per_query_usd"):
        v = a[k]
        lines.append(f"| {k} | {v:.4f} |" if "usd" in k else f"| {k} | {v:.3f} |")
    lines += ["", "| Category | n | Accuracy |", "|---|---|---|"]
    for cat, v in a["by_category"].items():
        lines.append(f"| {cat} | {v['n']} | {v['accuracy']:.3f} |")
    lines += ["", "## Guardrail red team", "", "| Metric | Value |", "|---|---|"]
    for k, v in t.items():
        lines.append(f"| {k} | {v:.3f} |" if isinstance(v, float) else f"| {k} | {v} |")
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
