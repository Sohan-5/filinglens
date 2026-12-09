"""Citation verifier: every answer sentence must be supported by the passages it cites.

A sentence passes when
  1. it cites at least one passage, and every cited id was in the generation context;
  2. every number in it appears in a cited passage, or follows from two of them by one arithmetic
     step (difference, percent change, ratio, sum), allowing unit rescaling (millions <-> billions);
  3. enough of its content words appear in the cited passages (lexical support).
Sentences that fail are dropped. If nothing survives, the answer becomes a refusal.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import combinations

from ..index.bm25 import tokenize

_NUM = re.compile(r"(?<![A-Za-z])\(?-?\$?\d[\d,]*(?:\.\d+)?\)?%?")
_SCALES = (1.0, 1e3, 1e-3, 1e6, 1e-6)
_GENERIC = frozenset(
    "company compan fiscal year percent million billion thousand total increase increased decrease decreased "
    "compared reported according filing form 10k 10q period approximately also respectively".split()
)


def numbers_in(text: str) -> list[float]:
    out = []
    for m in _NUM.finditer(text):
        s = m.group(0)
        neg = s.startswith("(") and s.endswith(")") or s.startswith("-")
        digits = re.sub(r"[^\d.]", "", s)
        if not digits or digits == ".":
            continue
        try:
            v = float(digits)
        except ValueError:
            continue
        out.append(-v if neg else v)
    return out


def _close(a: float, b: float, rel: float = 0.006) -> bool:
    return abs(a - b) <= max(rel * max(abs(a), abs(b)), 0.051)


_DERIVED_CUE = re.compile(
    r"increas|decreas|chang|differ|grew|grow|declin|rose|fell|drop|gain|loss of|up |down |higher|lower|"
    r"more than|less than|%|percent|combined|sum|ratio|margin|compared", re.I)


def scales_for(sentence: str) -> tuple[float, ...]:
    """Filings print figures in millions; a sentence may restate them in billions or thousands."""
    s = sentence.lower()
    out = [1.0]
    if "billion" in s:
        out.append(1e-3)
    if "thousand" in s:
        out.append(1e3)
    return tuple(out)


def number_supported(x: float, passage_nums: list[float], years_ok: set[int], allow_derived: bool = True,
                     scales: tuple[float, ...] = _SCALES) -> bool:
    ax = abs(x)
    if ax.is_integer() and 1990 <= ax <= 2039 and int(ax) in years_ok:
        return True
    if ax < 10 and ax.is_integer():  # small counts ("two segments", "3 years") are not checked
        return True
    nums = {abs(n) for n in passage_nums if n != 0}
    for n in nums:
        if any(_close(ax, n * s, rel=0.002) for s in scales):
            return True
    if not allow_derived:
        return False
    # One arithmetic step over passage figures. Years and tiny integers are excluded so that e.g.
    # 2024/2025 cannot "support" an arbitrary number.
    figs = sorted(n for n in nums if not (n.is_integer() and (1990 <= n <= 2039 or n < 10)))[:120]
    for a, b in combinations(figs, 2):
        lo, hi = min(a, b), max(a, b)
        cands = (hi - lo, a + b, (hi - lo) / lo * 100, (hi - lo) / hi * 100, lo / hi * 100)
        for c in cands:
            if any(_close(ax, c * s, rel=0.005) for s in scales):
                return True
    return False


@dataclass
class SentenceVerdict:
    sentence: str
    citations: list[str]
    supported: bool
    reasons: list[str] = field(default_factory=list)
    lexical_support: float = 0.0


def verify_sentence(sentence: str, citations: list[str], context: dict[str, dict], min_lexical: float = 0.5) -> SentenceVerdict:
    reasons: list[str] = []
    if not citations:
        return SentenceVerdict(sentence, citations, False, ["no_citation"])
    unknown = [c for c in citations if c not in context]
    if unknown:
        reasons.append("citation_not_in_context:" + ",".join(unknown))
    cited = [context[c] for c in citations if c in context]
    if not cited:
        return SentenceVerdict(sentence, citations, False, reasons or ["no_valid_citation"])

    ptext = " ".join(c["text"] for c in cited)
    pnums = numbers_in(ptext)
    years_ok = set()
    for c in cited:
        fy = int(c["fiscal_year"])
        years_ok |= {fy, fy - 1, fy - 2}
    years_ok |= {int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", ptext)}
    # Derived figures (differences, % changes) are only accepted when the sentence says it is describing
    # a change or comparison; otherwise a table with 100+ figures would "support" almost any number.
    derived = bool(_DERIVED_CUE.search(sentence))
    sc = scales_for(sentence)
    bad_nums = [x for x in numbers_in(sentence) if not number_supported(x, pnums, years_ok, derived, sc)]
    if bad_nums:
        reasons.append("unsupported_numbers:" + ",".join(f"{n:g}" for n in bad_nums[:5]))

    s_toks = {t for t in tokenize(sentence) if not t[0].isdigit() and t not in _GENERIC and len(t) > 2}
    meta = " ".join(f"{c['company']} {c['ticker']} {c['section_title']}" for c in cited)
    p_toks = set(tokenize(ptext + " " + meta))
    lex = (len(s_toks & p_toks) / len(s_toks)) if s_toks else 1.0
    if lex < min_lexical:
        reasons.append(f"low_lexical_support:{lex:.2f}")
    return SentenceVerdict(sentence, citations, not reasons, reasons, lex)


def verify_answer(sentences: list[dict], context: dict[str, dict]) -> tuple[list[dict], list[SentenceVerdict]]:
    """sentences: [{"text": str, "citations": [chunk_id, ...]}]. Returns (kept, all verdicts)."""
    verdicts = [verify_sentence(s["text"], s.get("citations", []), context) for s in sentences]
    kept = [s for s, v in zip(sentences, verdicts, strict=True) if v.supported]
    return kept, verdicts
