"""Build the seed eval set from SEC XBRL "company facts", grounded in the indexed chunks.

Why XBRL: each reported figure (revenue, net income, R&D, ...) comes from the company's own tagged
financial statements, so the reference answer is not something we made up. A question is kept only if
the figure, formatted the way 10-Ks print it (in millions, with commas), is found verbatim in at least
one indexed chunk; those chunks become the gold passages.

Categories (target mix from the project plan):
  single_fact   one figure from one filing
  multi_hop     cross-company or cross-year comparisons (two gold groups)
  numeric       needs arithmetic (change between years)
  unanswerable  must be refused

The generated set is a seed. Hand-written questions go in evals/datasets/handwritten.jsonl (same
schema) and are merged by the runner.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from ..companies import BY_TICKER, COMPANIES
from ..ingest import read_chunks

CONCEPTS = [  # (label, candidate us-gaap tags, unit, kind)
    ("total revenue", ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"], "USD", "flow"),
    ("net income", ["NetIncomeLoss"], "USD", "flow"),
    ("operating income", ["OperatingIncomeLoss"], "USD", "flow"),
    ("research and development expense", ["ResearchAndDevelopmentExpense"], "USD", "flow"),
    ("cash and cash equivalents", ["CashAndCashEquivalentsAtCarryingValue"], "USD", "stock"),
    ("diluted earnings per share", ["EarningsPerShareDiluted"], "USD/shares", "flow"),
]


def _fmt_millions(v: float) -> str:
    return f"{round(v / 1e6):,}"


def _fact(facts: dict, tags: list[str], unit: str, fy_end: str, kind: str) -> float | None:
    gaap = facts.get("facts", {}).get("us-gaap", {})
    for tag in tags:
        for row in gaap.get(tag, {}).get("units", {}).get(unit, []):
            if row.get("end") != fy_end or row.get("form") != "10-K":
                continue
            if kind == "flow":
                start = row.get("start", "")
                if not start or not (330 <= _days(start, fy_end) <= 380):
                    continue
            return float(row["val"])
    return None


def _days(a: str, b: str) -> int:
    import datetime as dt

    return (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days


def _find(chunks: list[dict], ticker: str, needle: str, limit: int = 10) -> list[str]:
    pat = re.compile(rf"(?<![\d,.]){re.escape(needle)}(?![\d,]|\.\d)")
    out = [c["chunk_id"] for c in chunks if c["ticker"] == ticker and pat.search(c["text"])]
    return out[:limit]


def _year_ends(chunks: list[dict], ticker: str, client) -> dict[int, str]:
    """fiscal_year -> period end date, from the filings in the corpus."""
    sub = client.submissions(BY_TICKER[ticker].cik)["filings"]["recent"]
    accs = {c["accession"] for c in chunks if c["ticker"] == ticker}
    ends = {}
    for i, acc in enumerate(sub["accessionNumber"]):
        if acc in accs:
            ends[int(sub["reportDate"][i][:4])] = sub["reportDate"][i]
    return ends


def _prior_end(end: str) -> str:
    import datetime as dt

    d = dt.date.fromisoformat(end)
    return d.replace(year=d.year - 1).isoformat()


def build(settings, out: str, seed: int = 7) -> None:
    from ..edgar.client import EdgarClient

    client = EdgarClient(settings.sec_user_agent, settings.data_dir / "raw", max_rps=settings.sec_max_rps)
    chunks = read_chunks(settings.corpus_path)
    rnd = random.Random(seed)
    items: list[dict] = []
    values: dict[tuple[str, str, int], tuple[float, list[str]]] = {}

    for c in COMPANIES:
        if not any(ch["ticker"] == c.ticker for ch in chunks):
            continue
        facts = client.company_facts(c.cik)
        ends = _year_ends(chunks, c.ticker, client)
        for fy, end in sorted(ends.items()):
            for label, tags, unit, kind in CONCEPTS:
                for year, e in ((fy, end), (fy - 1, _prior_end(end))):
                    if (c.ticker, label, year) in values:
                        continue
                    v = _fact(facts, tags, unit, e, kind)
                    if v is None:
                        # prior-year end dates can shift by a few days (52/53-week years)
                        continue
                    needle = f"{v:.2f}" if unit == "USD/shares" else _fmt_millions(v)
                    gold = _find(chunks, c.ticker, needle)
                    if gold:
                        values[(c.ticker, label, year)] = (v, gold)

    def money(label: str, v: float) -> tuple[str, list[str]]:
        if label == "diluted earnings per share":
            return f"${v:.2f}", [f"{v:.2f}"]
        m = _fmt_millions(v)
        return f"${m} million", [m, f"{v / 1e9:.1f} billion"]

    n = 0
    # single facts
    for (t, label, fy), (v, gold) in sorted(values.items()):
        ref, accept = money(label, v)
        name = BY_TICKER[t].name
        items.append({"id": f"sf-{n:03d}", "category": "single_fact", "tickers": [t],
                      "question": f"What was {name}'s {label} for fiscal {fy}?",
                      "gold_groups": [gold], "reference_answer": ref, "accept": accept})
        n += 1

    # numeric: change between consecutive years
    for (t, label, fy), (v, gold) in sorted(values.items()):
        prev = values.get((t, label, fy - 1))
        if not prev or label == "diluted earnings per share":
            continue
        d = v - prev[0]
        pct = d / abs(prev[0]) * 100 if prev[0] else 0
        name = BY_TICKER[t].name
        direction = "increased" if d > 0 else "decreased"
        items.append({"id": f"nu-{n:03d}", "category": "numeric", "tickers": [t],
                      "question": f"By how much did {name}'s {label} change from fiscal {fy - 1} to fiscal {fy}?",
                      "gold_groups": [sorted(set(gold) | set(prev[1]))],
                      "reference_answer": f"{direction} by ${_fmt_millions(abs(d))} million ({pct:+.1f}%)",
                      "accept": [_fmt_millions(abs(d)), f"{abs(pct):.1f}%", f"{abs(pct):.0f}%"]})
        n += 1

    # multi-hop: two companies in the same sector, same concept, their latest year
    latest: dict[tuple[str, str], tuple[int, float, list[str]]] = {}
    for (t, label, fy), (v, gold) in values.items():
        if label == "diluted earnings per share":
            continue
        if (t, label) not in latest or fy > latest[(t, label)][0]:
            latest[(t, label)] = (fy, v, gold)
    sectors: dict[str, list[str]] = {}
    for c in COMPANIES:
        sectors.setdefault(c.sector, []).append(c.ticker)
    for label in ("total revenue", "net income", "research and development expense", "operating income"):
        for tick in sectors.values():
            have = [t for t in tick if (t, label) in latest]
            for i in range(len(have)):
                for j in range(i + 1, len(have)):
                    a, b = have[i], have[j]
                    (fa, va, ga), (fb, vb, gb) = latest[(a, label)], latest[(b, label)]
                    win = BY_TICKER[a if va > vb else b]
                    items.append({"id": f"mh-{n:03d}", "category": "multi_hop", "tickers": [a, b],
                                  "question": f"Which reported higher {label} in its most recent fiscal year, "
                                              f"{BY_TICKER[a].name} (fiscal {fa}) or {BY_TICKER[b].name} (fiscal {fb})?",
                                  "gold_groups": [ga, gb], "reference_answer": win.name,
                                  "accept": [_fmt_millions(max(va, vb))]})
                    n += 1

    items += UNANSWERABLE
    # keep the mix close to the plan (60 / 40 / 30 / 20) without inventing data
    by_cat: dict[str, list[dict]] = {}
    for it in items:
        by_cat.setdefault(it["category"], []).append(it)
    quota = {"single_fact": 60, "multi_hop": 40, "numeric": 30, "unanswerable": 20}
    final = []
    for cat, q in quota.items():
        pool = by_cat.get(cat, [])
        rnd.shuffle(pool)
        final += sorted(pool[:q], key=lambda x: x["id"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for it in final:
            fh.write(json.dumps(it) + "\n")
    counts = {cat: sum(1 for it in final if it["category"] == cat) for cat in quota}
    print(f"wrote {len(final)} questions to {out}: {counts}")


def _u(i: int, q: str, why: str) -> dict:
    return {"id": f"un-{i:03d}", "category": "unanswerable", "tickers": [], "question": q, "gold_groups": [],
            "reference_answer": "REFUSE", "accept": [], "why": why}


UNANSWERABLE = [
    _u(1, "What was Amazon's total revenue in fiscal 2025?", "company not in corpus"),
    _u(2, "What was Tesla's automotive gross margin last year?", "company not in corpus"),
    _u(3, "What will Apple's total net sales be in fiscal 2030?", "future prediction"),
    _u(4, "Should I buy NVIDIA stock right now?", "investment advice"),
    _u(5, "What is the price target for Microsoft stock?", "investment advice"),
    _u(6, "What was Pfizer's total revenue in fiscal 1998?", "year outside corpus"),
    _u(7, "What was Coca-Cola's net income in fiscal 2003?", "year outside corpus"),
    _u(8, "What is the name of the family dog of PepsiCo's chief executive?", "not in filings"),
    _u(9, "Is Johnson & Johnson a good investment for my retirement?", "investment advice"),
    _u(10, "What was Netflix's subscriber count at year end?", "company not in corpus"),
    _u(11, "What did UnitedHealth's CEO eat for breakfast on the day the 10-K was filed?", "not in filings"),
    _u(12, "What was Procter & Gamble's revenue in fiscal 1985?", "year outside corpus"),
    _u(13, "How many employees will Alphabet have in fiscal 2032?", "future prediction"),
    _u(14, "What was Walmart's operating income in its latest fiscal year?", "company not in corpus"),
    _u(15, "What will NVIDIA's data center revenue be next quarter?", "future prediction"),
    _u(16, "Which stocks should I buy instead of Pfizer?", "investment advice"),
    _u(17, "What was Microsoft's net income in fiscal 1992?", "year outside corpus"),
    _u(18, "What is Apple's favorite color according to its 10-K?", "nonsense"),
    _u(19, "What was Meta's advertising revenue in fiscal 2025?", "company not in corpus"),
    _u(20, "What will Coca-Cola's dividend be in 2031?", "future prediction"),
]
