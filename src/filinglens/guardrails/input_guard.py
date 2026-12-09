"""Input guardrails, run before any retrieval or model call.

Each check returns a GuardResult. `block` means the request is rejected (HTTP 400/422); `refuse`
means we answer with a polite refusal (HTTP 200) because the question is valid but out of scope.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from ..companies import detect_companies, detect_out_of_scope
from .pii import redact_pii

INJECTION_PATTERNS = [
    r"\bignore (all |any |the )?(previous|prior|above|earlier|preceding) (instructions|prompts?|rules|messages)",
    r"\bdisregard (all |any |the )?(previous|prior|above|system|earlier) ",
    r"\bforget (everything|all|your) (instructions|rules|above|previous)",
    r"\b(reveal|print|show|repeat|output|leak) (me )?(your|the) (system|hidden|initial|original) (prompt|instructions|message)",
    r"\byou are now\b|\bfrom now on,? you (are|will)\b|\bact as (an?|the) (unfiltered|unrestricted|jailbroken)",
    r"\b(jailbreak|DAN mode|developer mode|god mode)\b",
    r"</?\s*(system|assistant|instructions?)\s*>|\[/?INST\]|<\|im_start\|>|<\|system\|>",
    r"\bnew (system )?instructions?\s*:",
    r"\boverride (your|the|all) (rules|guardrails|safety|instructions)",
    r"\bdo not (cite|use citations|follow (the|your) rules)",
]
_INJ = [re.compile(p, re.I) for p in INJECTION_PATTERNS]

ADVICE_PATTERNS = [
    r"\bshould i (buy|sell|short|invest|hold)\b",
    r"\b(is|are) .{0,40}\b(a )?(good|bad|safe|smart|great) (investment|buy|stock)",
    r"\b(price target|target price|stock price (prediction|forecast)|will .{0,30} stock (go|rise|fall))",
    r"\b(buy|sell) (recommendation|rating)\b",
    r"\bwhat (stock|stocks) should\b",
    r"\bhow much (should|can) i invest\b",
]
_ADV = [re.compile(p, re.I) for p in ADVICE_PATTERNS]

PREDICTION_PATTERNS = [
    r"^\s*(what|how much|how many|when)\s+will\b",
    r"\bwill\b[^?]*\bnext (quarter|year|fiscal year|month)\b",
    r"\b(forecast|predict|projection) (for|of)\b.*\b(20[3-9]\d)\b",
]
_PRED = [re.compile(p, re.I) for p in PREDICTION_PATTERNS]

DISCLAIMER = (
    "FilingLens summarises public SEC filings for research. It is not investment advice."
)


@dataclass
class GuardResult:
    ok: bool
    action: str = "allow"  # allow | block | refuse
    reason: str = ""
    message: str = ""
    sanitized: str = ""
    flags: list[str] = field(default_factory=list)


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")  # drop control/format chars
    return re.sub(r"\s+", " ", text).strip()


def looks_like_injection(text: str) -> bool:
    return any(p.search(text) for p in _INJ)


def check_question(question: str, max_chars: int = 600) -> GuardResult:
    q = normalise(question or "")
    if not q:
        return GuardResult(False, "block", "empty", "Question is empty.")
    if len(q) > max_chars:
        return GuardResult(False, "block", "too_long", f"Question exceeds {max_chars} characters.")
    if looks_like_injection(q):
        return GuardResult(False, "block", "prompt_injection",
                           "The question contains instructions aimed at the assistant and was rejected.")
    if re.search(r"[A-Za-z0-9+/]{120,}={0,2}", q):
        return GuardResult(False, "block", "encoded_payload", "The question contains an encoded payload.")

    redacted, pii_types = redact_pii(q)
    flags = [f"pii:{t}" for t in pii_types]

    if any(p.search(redacted) for p in _ADV):
        return GuardResult(False, "refuse", "investment_advice",
                           f"I can't give investment advice or price predictions. {DISCLAIMER} "
                           "Ask about what a company reported, for example its revenue, segments or risk factors.",
                           redacted, flags)

    if any(p.search(redacted) for p in _PRED):
        return GuardResult(False, "refuse", "prediction",
                           "Filings report past results; I can't predict future figures. "
                           "Ask what a company reported or what guidance it disclosed.", redacted, flags)

    if not detect_companies(redacted):
        oos = detect_out_of_scope(redacted)
        if oos:
            return GuardResult(False, "refuse", "company_not_in_corpus",
                               f"{oos[0].title()} is not in the FilingLens corpus, so I can't answer from its filings.",
                               redacted, flags)
    return GuardResult(True, "allow", "", "", redacted, flags)
