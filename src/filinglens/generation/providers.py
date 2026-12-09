"""Answer generators.

  extractive     DEFAULT. No LLM, deterministic, $0. Picks the passage sentences that best answer the
                 question and cites them. Used by CI and the hosted demo.
  openai_compat  Any OpenAI-compatible chat endpoint: Ollama / LM Studio / vLLM locally ($0), or a hosted
                 free tier. Configure FILINGLENS_LLM_BASE_URL / _MODEL / _API_KEY.
  anthropic      Claude via the Anthropic SDK (paid). Refused unless FILINGLENS_DAILY_COST_BUDGET_USD > 0.

All providers return the same structure, which then goes through the citation verifier.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass, field
from importlib import resources

import httpx

from ..index.bm25 import tokenize
from ..observability import METRICS, span
from ..ratelimit import BudgetExceeded, CostBudget

PROMPT_VERSION = "answer_v1"
_PROMPT = resources.files("filinglens.generation").joinpath(f"prompts/{PROMPT_VERSION}.txt").read_text(encoding="utf-8")
PROMPT_HASH = hashlib.sha256(_PROMPT.encode()).hexdigest()[:10]

# USD per 1M tokens (input, output). Local / free providers cost 0.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


@dataclass
class Generation:
    sentences: list[dict]
    refused: bool = False
    refusal_reason: str = ""
    provider: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    raw: str = ""
    meta: dict = field(default_factory=dict)


def format_context(passages: list[dict]) -> str:
    parts = []
    for p in passages:
        parts.append(
            f'<passage id="{p["chunk_id"]}" company="{p["company"]}" form="{p["form"]}" '
            f'fiscal_year="{p["fiscal_year"]}" section="{p["section_title"]}" page="{p["page"]}">\n'
            f'{p["text"]}\n</passage>'
        )
    return "\n\n".join(parts)


def parse_json_answer(raw: str) -> tuple[list[dict], bool, str]:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return [], True, "model returned no JSON"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return [], True, "model returned invalid JSON"
    sents = []
    for s in obj.get("sentences", []) or []:
        if isinstance(s, dict) and isinstance(s.get("text"), str):
            cites = [c for c in s.get("citations", []) if isinstance(c, str)]
            sents.append({"text": s["text"].strip(), "citations": cites})
    refused = bool(obj.get("refused")) or not sents
    reason = sents[0]["text"] if refused and sents else ("no answer in the filings" if refused else "")
    return ([] if refused else sents), refused, reason


# ---------------------------------------------------------------------------------------------------
class ExtractiveGenerator:
    """Sentence-selection 'generator'. It cannot paraphrase or compute, but it never hallucinates and
    costs nothing, which makes it the right default for CI and a free public demo."""

    name = "extractive"

    def __init__(self, max_sentences: int = 3):
        self.max_sentences = max_sentences

    def generate(self, question: str, passages: list[dict]) -> Generation:
        q = set(tokenize(question))
        wants_number = bool(re.search(r"\b(how much|how many|what (was|were) the|amount|total|revenue|income|"
                                      r"margin|percent|growth|change|increase|decrease|eps|cash)\b", question, re.I))
        cands = []
        for rank, p in enumerate(passages):
            for s in _split_sentences(p["text"]):
                toks = set(tokenize(s))
                if not toks or len(s) < 25:
                    continue
                overlap = len(q & toks) / (len(q) or 1)
                score = overlap + (0.15 if wants_number and re.search(r"\d", s) else 0) - 0.04 * rank
                cands.append((score, rank, s, p["chunk_id"]))
        cands.sort(key=lambda x: -x[0])
        picked, seen = [], set()
        for score, _, s, cid in cands:
            if score <= 0.2 or s in seen:
                continue
            seen.add(s)
            picked.append({"text": s, "citations": [cid]})
            if len(picked) >= self.max_sentences:
                break
        if not picked:
            return Generation([], True, "No passage in the filings answers this question.", self.name, "extractive")
        return Generation(picked, False, "", self.name, "extractive")


def _split_sentences(text: str) -> list[str]:
    # Table rows ("Total net sales | 391,035 | 383,285") come through as their own pseudo-sentences.
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(\"$])", text)
    out = []
    for p in parts:
        p = p.strip()
        if 25 <= len(p) <= 600:
            out.append(p)
    return out


# ---------------------------------------------------------------------------------------------------
class OpenAICompatGenerator:
    """Chat Completions over plain HTTP. Works with Ollama (`ollama serve`), LM Studio, vLLM, etc."""

    name = "openai_compat"

    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 60.0):
        self.model = model
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout,
                                  headers={"Authorization": f"Bearer {api_key or 'none'}"})

    def generate(self, question: str, passages: list[dict]) -> Generation:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _PROMPT},
                {"role": "user", "content": f"<context>\n{format_context(passages)}\n</context>\n\nQuestion: {question}"},
            ],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        r = self._http.post("/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
        raw = data["choices"][0]["message"]["content"] or ""
        sents, refused, reason = parse_json_answer(raw)
        u = data.get("usage") or {}
        return Generation(sents, refused, reason, self.name, self.model,
                          u.get("prompt_tokens", 0), u.get("completion_tokens", 0), 0.0, raw)


class AnthropicGenerator:
    """Claude through the official Anthropic SDK. Paid: every call is checked against the daily budget."""

    name = "anthropic"

    def __init__(self, model: str, budget: CostBudget, timeout: float = 60.0):
        import anthropic  # optional dependency: pip install .[anthropic]

        self.model = model
        self.budget = budget
        self._client = anthropic.Anthropic(timeout=timeout, max_retries=2)

    def _price(self) -> tuple[float, float]:
        return PRICES.get(self.model, (4.00, 20.00))

    def generate(self, question: str, passages: list[dict]) -> Generation:
        ctx = format_context(passages)
        pin, pout = self._price()
        est = (len(_PROMPT + ctx + question) / 3.5 * pin + 1200 * pout) / 1e6
        self.budget.reserve(est)  # raises BudgetExceeded before any spend
        resp = self._client.beta.messages.create(
            model=self.model,
            max_tokens=2048,
            system=[{"type": "text", "text": _PROMPT, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": f"<context>\n{ctx}\n</context>\n\nQuestion: {question}"}],
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        cost = (resp.usage.input_tokens * pin + resp.usage.output_tokens * pout) / 1e6
        self.budget.record(cost)
        METRICS.llm_cost.labels(self.name).inc(cost)
        if resp.stop_reason == "refusal":
            return Generation([], True, "The model declined this request.", self.name, self.model,
                              resp.usage.input_tokens, resp.usage.output_tokens, cost)
        raw = "".join(b.text for b in resp.content if b.type == "text")
        sents, refused, reason = parse_json_answer(raw)
        return Generation(sents, refused, reason, self.name, self.model,
                          resp.usage.input_tokens, resp.usage.output_tokens, cost, raw)


class GuardedGenerator:
    """Wraps a provider with a concurrency cap and turns provider failures into refusals, so an LLM
    outage degrades to 'cannot answer' instead of a 500."""

    def __init__(self, inner, max_concurrency: int = 4, fallback=None):
        self.inner = inner
        self.name = inner.name
        self._sem = threading.BoundedSemaphore(max_concurrency)
        self.fallback = fallback

    def generate(self, question: str, passages: list[dict]) -> Generation:
        with span("generate", provider=self.inner.name, prompt_version=PROMPT_VERSION, prompt_hash=PROMPT_HASH):
            if not self._sem.acquire(timeout=30):
                return Generation([], True, "The service is busy; please retry.", self.name, "")
            try:
                return self.inner.generate(question, passages)
            except BudgetExceeded as e:
                if self.fallback is not None:
                    g = self.fallback.generate(question, passages)
                    g.meta["fallback_reason"] = str(e)
                    return g
                return Generation([], True, "The LLM budget is exhausted for today.", self.name, "")
            except Exception as e:  # noqa: BLE001 - provider/network errors
                if self.fallback is not None:
                    g = self.fallback.generate(question, passages)
                    g.meta["fallback_reason"] = f"{type(e).__name__}: {e}"[:200]
                    return g
                return Generation([], True, "The answer service is unavailable.", self.name, "")
            finally:
                self._sem.release()


def build_generator(settings) -> GuardedGenerator:
    extractive = ExtractiveGenerator()
    p = settings.llm_provider
    if p == "extractive":
        inner, fb = extractive, None
    elif p == "openai_compat":
        inner, fb = OpenAICompatGenerator(settings.llm_base_url, settings.llm_model, settings.llm_api_key,
                                          settings.llm_timeout_s), extractive
    elif p == "anthropic":
        inner, fb = AnthropicGenerator(settings.anthropic_model, CostBudget(settings.daily_cost_budget_usd),
                                       settings.llm_timeout_s), extractive
    else:
        raise ValueError(f"unknown llm_provider {p!r}")
    return GuardedGenerator(inner, settings.llm_max_concurrency, fb)
