"""The question-answering pipeline as a small state graph.

  guard -> plan -> retrieve -> screen -> generate -> verify -> finalize
     \\_____________ (blocked / refused) ______________________/

Nodes are plain functions over a dict state. `build_graph` compiles them with LangGraph when it is
installed (pip install .[agent]); otherwise `SequentialGraph` runs the same nodes in order. The planner
is rule-based (no LLM): multi-company and multi-year questions fan out into one sub-query each.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ..companies import BY_TICKER
from ..guardrails import DISCLAIMER, check_question, screen_passages, verify_answer
from ..guardrails.pii import redact_pii
from ..observability import METRICS, span
from ..retrieval import parse_query

State = dict[str, Any]


@dataclass
class Deps:
    retriever: Any  # Retriever, or an MCP-backed client with the same .search signature
    generator: Any
    settings: Any


def plan_subqueries(question: str) -> list[dict]:
    info = parse_query(question)
    tickers = info.tickers or [None]
    subs = []
    if len(tickers) > 1:
        for t in tickers:
            name = BY_TICKER[t].name
            subs.append({"query": f"{name} {question}", "tickers": [t]})
    else:
        t = tickers[0]
        subs.append({"query": question, "tickers": [t] if t else None})
        if len(info.years) > 1 and t:
            for y in info.years:
                subs.append({"query": f"{question} fiscal {y}", "tickers": [t]})
    return subs


def make_nodes(deps: Deps):
    s = deps.settings

    def guard(st: State) -> State:
        with span("guard.input"):
            g = check_question(st["question"], s.max_question_chars)
        st["guard"] = {"action": g.action, "reason": g.reason, "flags": g.flags}
        if g.action == "block":
            METRICS.guardrail_blocks.labels(g.reason).inc()
            st.update(status="blocked", refusal=g.message)
        elif g.action == "refuse":
            METRICS.refusals.labels(g.reason).inc()
            st.update(status="refused", refusal=g.message)
        else:
            st["clean_question"] = g.sanitized
        return st

    def plan(st: State) -> State:
        st["plan"] = plan_subqueries(st["clean_question"])
        return st

    covered: dict[str, set[int]] = {}
    for c in getattr(deps.retriever.index, "chunks", []):
        fy = int(c["fiscal_year"])
        covered.setdefault(c["ticker"], set()).update({fy, fy - 1, fy - 2})  # a 10-K reports up to 3 years

    def retrieve(st: State) -> State:
        info = parse_query(st["clean_question"])
        if info.years and info.tickers and covered:
            have = set().union(*(covered.get(t, set()) for t in info.tickers))
            if not set(info.years) & have:
                METRICS.refusals.labels("year_not_in_corpus").inc()
                span_years = f"{min(have)}-{max(have)}" if have else "none"
                st.update(status="refused", refusal=f"The indexed filings cover fiscal {span_years} for this company, "
                                                    f"so I can't answer about {', '.join(map(str, info.years))}.")
                return st
        k = st.get("k") or s.top_k
        merged: dict[str, Any] = {}
        for sq in st["plan"]:
            for h in deps.retriever.search(sq["query"], k=k, mode=st.get("mode") or s.retrieval_mode,
                                           tickers=sq["tickers"]):
                if h.chunk_id not in merged or h.score > merged[h.chunk_id].score:
                    merged[h.chunk_id] = h
        hits = sorted(merged.values(), key=lambda h: -h.score)[: max(k, 3 * len(st["plan"]))]
        st["hits"] = hits
        best = max((h.rerank_score for h in hits if h.rerank_score is not None), default=None)
        st["best_rerank"] = best
        if not hits or (best is not None and best < s.refusal_threshold):
            METRICS.refusals.labels("low_retrieval_confidence").inc()
            st.update(status="refused", refusal="I couldn't find this in the filings I have, so I won't guess.")
        return st

    def screen(st: State) -> State:
        with span("guard.context"):
            clean, flagged = screen_passages(st["hits"])
        st["hits"], st["flagged_chunks"] = clean, flagged
        if not clean:
            st.update(status="refused", refusal="The relevant passages were quarantined by the injection filter.")
        return st

    def generate(st: State) -> State:
        st["generation"] = deps.generator.generate(st["clean_question"], [h.chunk for h in st["hits"]])
        if st["generation"].refused:
            METRICS.refusals.labels("generator").inc()
            st.update(status="refused", refusal=st["generation"].refusal_reason)
        return st

    def verify(st: State) -> State:
        ctx = {h.chunk_id: h.chunk for h in st["hits"]}
        with span("verify"):
            kept, verdicts = verify_answer(st["generation"].sentences, ctx)
        st["verdicts"] = verdicts
        dropped = len(verdicts) - len(kept)
        if dropped:
            METRICS.dropped_sentences.inc(dropped)
        st["sentences"] = [{**k, "text": redact_pii(k["text"])[0]} for k in kept]
        if not kept:
            METRICS.refusals.labels("verifier").inc()
            st.update(status="refused", refusal="I found related passages, but none of the drafted claims could be verified against them.")
        else:
            st["status"] = "answered"
        return st

    return {"guard": guard, "plan": plan, "retrieve": retrieve, "screen": screen, "generate": generate, "verify": verify}


def _route(nxt: str):
    def r(st: State) -> str:
        return "end" if st.get("status") in ("blocked", "refused") else nxt
    return r


ORDER = ["guard", "plan", "retrieve", "screen", "generate", "verify"]


class SequentialGraph:
    def __init__(self, nodes):
        self.nodes = nodes

    def invoke(self, st: State) -> State:
        for name in ORDER:
            st = self.nodes[name](st)
            if st.get("status") in ("blocked", "refused"):
                break
        return st


def build_graph(deps: Deps, use_langgraph: bool = True):
    nodes = make_nodes(deps)
    if use_langgraph:
        try:
            from langgraph.graph import END, StateGraph
        except ImportError:
            use_langgraph = False
    if not use_langgraph:
        return SequentialGraph(nodes)

    g = StateGraph(dict)
    for name, fn in nodes.items():
        g.add_node(name, fn)
    g.set_entry_point("guard")
    for a, b in zip(ORDER, ORDER[1:], strict=False):
        g.add_conditional_edges(a, _route(b), {b: b, "end": END})
    g.add_edge("verify", END)
    return g.compile()


class Answerer:
    """Public entry point used by the API, CLI, MCP server and eval harness."""

    def __init__(self, deps: Deps, use_langgraph: bool = True):
        self.deps = deps
        self.graph = build_graph(deps, use_langgraph)

    def ask(self, question: str, mode: str | None = None, k: int | None = None) -> dict:
        t0 = time.perf_counter()
        with span("ask", mode=mode or self.deps.settings.retrieval_mode):
            st = self.graph.invoke({"question": question, "mode": mode, "k": k, "status": "running"})
        return to_response(st, time.perf_counter() - t0)


def to_response(st: State, elapsed: float) -> dict:
    gen = st.get("generation")
    hits = st.get("hits") or []
    used = {c for s in st.get("sentences", []) for c in s["citations"]}
    citations = [
        {"chunk_id": h.chunk_id, "company": h.chunk["company"], "ticker": h.chunk["ticker"], "form": h.chunk["form"],
         "fiscal_year": h.chunk["fiscal_year"], "section": h.chunk["section_title"], "page": h.chunk["page"],
         "url": h.chunk["url"], "text": h.chunk["text"], "score": round(h.score, 4)}
        for h in hits if h.chunk_id in used
    ]
    verdicts = st.get("verdicts") or []
    return {
        "status": st.get("status"),
        "answer": " ".join(s["text"] for s in st.get("sentences", [])) if st.get("status") == "answered" else st.get("refusal", ""),
        "sentences": st.get("sentences", []) if st.get("status") == "answered" else [],
        "citations": citations,
        "retrieved": [h.chunk_id for h in hits],
        "flagged_chunks": st.get("flagged_chunks", []),
        "guard": st.get("guard", {}),
        "verifier": {
            "checked": len(verdicts),
            "supported": sum(v.supported for v in verdicts),
            "dropped": [{"sentence": v.sentence, "reasons": v.reasons} for v in verdicts if not v.supported],
        },
        "provider": getattr(gen, "provider", None),
        "model": getattr(gen, "model", None),
        "fallback_reason": (gen.meta.get("fallback_reason") if gen else None),
        "cost_usd": round(getattr(gen, "cost_usd", 0.0), 6),
        "latency_ms": round(elapsed * 1000, 1),
        "disclaimer": DISCLAIMER,
    }
