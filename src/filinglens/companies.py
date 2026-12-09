"""The companies in the corpus: 10 issuers across 3 sectors."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Company:
    ticker: str
    cik: int
    name: str
    sector: str
    aliases: tuple[str, ...] = field(default_factory=tuple)

    @property
    def cik10(self) -> str:
        return f"{self.cik:010d}"


COMPANIES: tuple[Company, ...] = (
    Company("AAPL", 320193, "Apple Inc.", "Technology", ("apple",)),
    Company("MSFT", 789019, "Microsoft Corporation", "Technology", ("microsoft",)),
    Company("NVDA", 1045810, "NVIDIA Corporation", "Technology", ("nvidia",)),
    Company("GOOGL", 1652044, "Alphabet Inc.", "Technology", ("alphabet", "google")),
    Company("JNJ", 200406, "Johnson & Johnson", "Healthcare", ("johnson & johnson", "johnson and johnson", "j&j")),
    Company("PFE", 78003, "Pfizer Inc.", "Healthcare", ("pfizer",)),
    Company("UNH", 731766, "UnitedHealth Group Incorporated", "Healthcare", ("unitedhealth", "united health")),
    Company("KO", 21344, "The Coca-Cola Company", "Consumer Staples", ("coca-cola", "coca cola", "coke")),
    Company("PEP", 77476, "PepsiCo, Inc.", "Consumer Staples", ("pepsico", "pepsi")),
    Company("PG", 80424, "The Procter & Gamble Company", "Consumer Staples", ("procter & gamble", "procter and gamble", "p&g")),
)

BY_TICKER = {c.ticker: c for c in COMPANIES}


def detect_companies(text: str) -> list[str]:
    """Return tickers of corpus companies mentioned in `text` (by ticker symbol or alias)."""
    found: list[str] = []
    low = text.lower()
    for c in COMPANIES:
        hit = any(re.search(rf"(?<![a-z]){re.escape(a)}(?![a-z])", low) for a in c.aliases)
        hit = hit or re.search(rf"(?<![A-Za-z$]){c.ticker}(?![A-Za-z])", text) is not None
        if hit and c.ticker not in found:
            found.append(c.ticker)
    return found


# Well-known issuers that are NOT in the corpus; used to refuse out-of-scope questions early.
OUT_OF_SCOPE_NAMES = (
    "amazon", "tesla", "meta", "facebook", "netflix", "walmart", "costco", "jpmorgan", "goldman",
    "berkshire", "exxon", "chevron", "intel", "amd", "oracle", "salesforce", "merck", "abbvie", "eli lilly",
    "nike", "starbucks", "mcdonald", "boeing", "disney", "ibm",
)


def detect_out_of_scope(text: str) -> list[str]:
    low = text.lower()
    return [n for n in OUT_OF_SCOPE_NAMES if re.search(rf"(?<![a-z]){re.escape(n)}(?![a-z])", low)]
