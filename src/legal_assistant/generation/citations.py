"""Extract and verify the legal references an answer cites.

Used twice:
* at answer time — references that are not among the retrieved sources are flagged to the user;
* at evaluation time — citation precision / recall / hallucination metrics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..codes import canonical_title, find_code_in_text
from ..models import RetrievedChunk
from ..text import normalize_article_number

_NUM = r"(?:[LRDA]\s?\.?\s?)?\d{1,4}(?:-\d{1,4}){0,3}(?:\s?(?:bis|ter|quater|quinquies|(?-i:[A-F])\b))?"
# [Code du travail, art. L1234-1]  /  [Code civil, article 1240]
BRACKET_RE = re.compile(r"\[\s*(?P<code>[^\[\],]{3,80}?)\s*,\s*art(?:icle)?s?\.?\s*(?P<num>" + _NUM + r")\s*\]", re.I)
# "l'article L1234-1 du Code du travail" / "article 1240 du code civil"
INLINE_RE = re.compile(
    r"\bart(?:icle)?s?\.?\s+(?P<num>" + _NUM + r")(?:\s+(?:du|de la|de l'|des)\s+(?P<code>code[^.,;:)\]\n]{0,60}|cgi))?",
    re.I,
)


@dataclass(frozen=True)
class Citation:
    code: str | None  # canonical code title when known
    number: str

    def matches(self, code: str | None, number: str) -> bool:
        if normalize_article_number(number) != self.number:
            return False
        return self.code is None or code is None or self.code == code

    def __str__(self) -> str:
        return f"{self.code or '?'}, art. {self.number}"


def extract_citations(answer: str) -> list[Citation]:
    found: list[Citation] = []
    spans: list[tuple[int, int]] = []
    for m in BRACKET_RE.finditer(answer):
        code = canonical_title(m.group("code")) or m.group("code").strip()
        found.append(Citation(code, normalize_article_number(m.group("num"))))
        spans.append(m.span())
    for m in INLINE_RE.finditer(answer):
        if any(a <= m.start() < b for a, b in spans):
            continue
        code = find_code_in_text(m.group("code")) if m.group("code") else None
        found.append(Citation(code, normalize_article_number(m.group("num"))))
    out: list[Citation] = []
    for c in found:
        # drop code-less duplicates of a fully qualified citation
        if c in out or (c.code is None and any(o.number == c.number for o in out)):
            continue
        out.append(c)
    return out


def unverified_citations(answer: str, sources: list[RetrievedChunk]) -> list[Citation]:
    """Citations that do not correspond to any retrieved source (possible hallucinations)."""
    cited = extract_citations(answer)
    return [c for c in cited if not any(c.matches(s.chunk.code_title, s.chunk.number) for s in sources)]
