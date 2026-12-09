"""Split 10-K / 10-Q text into Items (sections) while tracking page numbers."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .html_to_text import PAGE_BREAK

SECTION_TITLES = {
    "item1": "Business",
    "item1a": "Risk Factors",
    "item1b": "Unresolved Staff Comments",
    "item1c": "Cybersecurity",
    "item2": "Properties",
    "item3": "Legal Proceedings",
    "item4": "Mine Safety Disclosures",
    "item5": "Market for Registrant's Common Equity",
    "item6": "[Reserved]",
    "item7": "Management's Discussion and Analysis",
    "item7a": "Quantitative and Qualitative Disclosures About Market Risk",
    "item8": "Financial Statements and Supplementary Data",
    "item9": "Changes in and Disagreements with Accountants",
    "item9a": "Controls and Procedures",
    "item9b": "Other Information",
    "item9c": "Disclosure Regarding Foreign Jurisdictions",
    "item10": "Directors, Executive Officers and Corporate Governance",
    "item11": "Executive Compensation",
    "item12": "Security Ownership",
    "item13": "Certain Relationships and Related Transactions",
    "item14": "Principal Accountant Fees and Services",
    "item15": "Exhibits and Financial Statement Schedules",
    "item16": "Form 10-K Summary",
}

_ITEM_RE = re.compile(r"^[ \t]*item[ \t]*(1[0-6]|[1-9])[ \t]*([abc])?[ \t]*[\.\:\-—–]?(?=\s|$)", re.I | re.M)


@dataclass
class Section:
    key: str
    title: str
    text: str  # may contain PAGE_BREAK markers
    start_page: int


def split_sections(text: str) -> list[Section]:
    """Return sections in document order. For each Item, the longest span wins, which skips the
    table-of-contents entries and keeps the body. Text before the first Item becomes 'cover'."""
    matches = list(_ITEM_RE.finditer(text))
    if not matches:
        return [Section("full", "Full document", text, 1)]

    # Some filers repeat "Item 1A" as a running page header; consecutive headings for the same item are
    # merged into one segment before choosing the longest segment per item.
    segs: list[list] = []  # [key, start, end]
    for i, m in enumerate(matches):
        key = f"item{m.group(1)}{(m.group(2) or '').lower()}"
        if key not in SECTION_TITLES:
            continue
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        if segs and segs[-1][0] == key:
            segs[-1][2] = end
        else:
            segs.append([key, m.start(), end])
    spans: dict[str, tuple[int, int]] = {}
    for key, s, e in segs:
        if key not in spans or (e - s) > (spans[key][1] - spans[key][0]):
            spans[key] = (s, e)

    ordered = sorted(spans.items(), key=lambda kv: kv[1][0])
    out: list[Section] = []
    for key, (s, e) in ordered:
        page = text.count(PAGE_BREAK, 0, s) + 1
        out.append(Section(key, SECTION_TITLES[key], text[s:e].strip(), page))
    return out
