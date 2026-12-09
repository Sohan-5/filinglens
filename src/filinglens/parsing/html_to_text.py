"""Turn an EDGAR (inline-XBRL) HTML filing into plain text with page markers."""

from __future__ import annotations

import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

PAGE_BREAK = "\f"
_BLOCK_TAGS = ("p", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "br", "table", "section")
_PB_STYLE = re.compile(r"page-break-(before|after)\s*:\s*always|break-(before|after)\s*:\s*page", re.I)

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


def html_to_text(html: bytes | str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style", "head", "title"]):
        t.decompose()
    for t in soup.find_all(["ix:header"]):
        t.decompose()
    for t in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        t.decompose()

    for t in soup.find_all(style=_PB_STYLE):
        style = t.get("style", "")
        marker = soup.new_string(f"\n{PAGE_BREAK}\n")
        if re.search(r"(page-break|break)-before", style, re.I):
            t.insert_before(marker)
        else:
            t.insert_after(marker)
    for t in soup.find_all("hr"):
        t.replace_with(soup.new_string(f"\n{PAGE_BREAK}\n"))

    for t in soup.find_all(["td", "th"]):
        t.append(soup.new_string(" | "))
    for t in soup.find_all(_BLOCK_TAGS):
        t.append(soup.new_string("\n"))

    text = soup.get_text("")
    text = text.replace("\xa0", " ").replace("​", "")
    lines = []
    for line in text.split("\n"):
        if PAGE_BREAK in line:
            rest = line.replace(PAGE_BREAK, " ").strip()
            if rest:
                lines.append(rest)
            lines.append(PAGE_BREAK)
            continue
        line = re.sub(r"[ \t\r]+", " ", line).strip()
        line = re.sub(r"(\s*\|\s*)+$", "", line)  # trailing empty cells
        line = re.sub(r"(\|\s*){2,}", "| ", line)  # runs of empty cells
        line = re.sub(r"\$\s*\|\s*", "$", line)  # "$ | 391,035" -> "$391,035"
        line = re.sub(r"\|\s*\)", ")", line)
        line = re.sub(r"\(\s*\|\s*", "(", line)
        line = re.sub(r"\s*\|\s*%", "%", line)
        if line:
            lines.append(line)
    out = "\n".join(lines)
    out = re.sub(rf"(\n?{PAGE_BREAK}\n?)+", f"\n{PAGE_BREAK}\n", out)
    return out.strip()
