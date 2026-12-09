import pytest

from filinglens.ingest import parse_filing
from filinglens.parsing import PAGE_BREAK, chunk_spans, html_to_text, split_sections

HTML = """<html><body>
<ix:header><ix:hidden>should-not-appear</ix:hidden></ix:header>
<div style="display:none">hidden junk</div>
<p>Table of Contents</p>
<p>Item 1. Business 3</p><p>Item 1A. Risk Factors 5</p><p>Item 7. Management's Discussion 9</p>
<div style="page-break-after:always"></div>
<p>Item 1. Business</p>
<p>We design and sell widgets and related services worldwide through direct and indirect channels across many markets.</p>
<div style="page-break-after:always"></div>
<p>Item 1A. Risk Factors</p>
<p>Our business depends on suppliers and is exposed to tariffs, export controls and currency fluctuations in many regions.</p>
<div style="page-break-after:always"></div>
<p>Item 7. Management's Discussion and Analysis</p>
<table><tr><td>Total net sales</td><td>$</td><td>416,161</td><td>$</td><td>391,035</td></tr></table>
<p>Net sales increased 6% compared to the prior year due to higher demand for our products and services in all segments.</p>
</body></html>"""


def test_html_to_text_strips_hidden_and_marks_pages():
    t = html_to_text(HTML)
    assert "should-not-appear" not in t and "hidden junk" not in t
    assert t.count(PAGE_BREAK) == 3
    assert "Total net sales | $416,161 | $391,035" in t


def test_sections_skip_table_of_contents():
    secs = {s.key: s for s in split_sections(html_to_text(HTML))}
    assert set(secs) == {"item1", "item1a", "item7"}
    assert "widgets" in secs["item1"].text
    assert secs["item7"].start_page == 4
    assert "Net sales increased 6%" in secs["item7"].text


def test_parse_filing_records_have_metadata():
    meta = {"ticker": "ACME", "cik": 1, "company": "Acme", "form": "10-K", "fiscal_year": 2025,
            "filing_date": "2025-11-01", "accession": "0001-25-000001", "url": "u"}
    recs = parse_filing(HTML, meta, chunk_words=30, overlap=5)
    assert {r["section"] for r in recs} == {"item1", "item1a", "item7"}
    r7 = [r for r in recs if r["section"] == "item7"][0]
    assert r7["page"] == 4 and r7["chunk_id"].startswith("ACME-10K-2025-item7-")
    assert PAGE_BREAK not in r7["text"]


@pytest.mark.parametrize("n_words,size,overlap", [(0, 5, 1), (3, 5, 1), (5, 5, 1), (23, 5, 2), (100, 10, 0)])
def test_chunk_spans_cover_text_with_overlap(n_words, size, overlap):
    text = " ".join(f"w{i}" for i in range(n_words))
    spans = chunk_spans(text, size, overlap)
    if n_words == 0:
        assert spans == []
        return
    pieces = [text[s:e].split() for s, e in spans]
    assert all(len(p) <= size for p in pieces)
    assert pieces[0][0] == "w0" and pieces[-1][-1] == f"w{n_words - 1}"
    for a, b in zip(pieces, pieces[1:], strict=False):
        assert a[-overlap:] == b[:overlap] if overlap else True


def test_chunk_spans_rejects_bad_args():
    with pytest.raises(ValueError):
        chunk_spans("a b", 5, 5)
