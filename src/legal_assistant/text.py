"""Text utilities: French tokenisation, article-number normalisation, XML/HTML → plain text."""

from __future__ import annotations

import re
from functools import lru_cache

from unidecode import unidecode

FRENCH_STOPWORDS = set(
    """
    a au aux avec ce ces cet cette dans de des du elle elles en et eux il ils je la le les leur leurs lui
    ma mais me meme mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te
    tes toi ton tu un une vos votre vous c d j l m n s t y ete etre avoir ai as avons avez ont est sont
    etait sera seront fait faire peut peuvent doit doivent dont ainsi alors aussi autre autres car
    chaque comme cela celui celle ceux donc deja encore entre ici leur lors meme moins plus puis quand
    si sans selon sous tout tous toute toutes tres sinon quel quelle quels quelles quoi comment combien
    est-ce estce ca
    """.split()
)

_EXPLICIT_ARTICLE_RE = re.compile(
    r"\bart(?:icle)?s?\.?\s+"
    r"(?P<num>(?:[LRDA]\s?\.?\s?\*?)?\d{1,4}(?:-\d{1,4}){0,3}(?:\s?(?:bis|ter|quater|quinquies|(?-i:[A-F])\b))?)",
    re.IGNORECASE,
)
_PREFIXED_NUM_RE = re.compile(r"\b(?P<num>[LRD]\.?\s?\d{1,4}(?:-\d{1,4}){1,3})\b")


def normalize_article_number(num: str | None) -> str:
    """'L. 1221-19' → 'L1221-19'; 'l1234-9' → 'L1234-9'; '4 b' → '4 B'; '1240' → '1240'."""
    if not num:
        return ""
    s = num.strip().replace("*", "")
    s = re.sub(r"^(?:art(?:icle)?s?\.?\s+)", "", s, flags=re.IGNORECASE)
    m = re.match(r"^([LRDA])\s*\.?\s*(\d.*)$", s, flags=re.IGNORECASE)
    if m:
        s = m.group(1).upper() + m.group(2)
    s = re.sub(r"\s*-\s*", "-", s)
    # suffix letters / latin ordinals: keep a single space before them
    s = re.sub(r"\s*\b(bis|ter|quater|quinquies)\b", lambda x: " " + x.group(1).lower(), s, flags=re.IGNORECASE)
    s = re.sub(r"(\d)\s*([A-Fa-f])$", lambda x: f"{x.group(1)} {x.group(2).upper()}", s)
    return re.sub(r"\s+", " ", s).strip()


def extract_article_mentions(text: str) -> list[str]:
    """Article numbers explicitly mentioned in a question ('article L1234-1', 'art. 1240', 'L. 3121-27')."""
    found: list[str] = []
    for m in _EXPLICIT_ARTICLE_RE.finditer(text):
        found.append(normalize_article_number(m.group("num")))
    for m in _PREFIXED_NUM_RE.finditer(text):
        found.append(normalize_article_number(m.group("num")))
    out: list[str] = []
    for n in found:
        if n and n not in out:
            out.append(n)
    return out


@lru_cache(maxsize=1)
def _stemmer():
    try:
        import snowballstemmer

        return snowballstemmer.stemmer("french")
    except ImportError:  # pragma: no cover - stemming is optional
        return None


def tokenize_fr(text: str, stem: bool = True) -> list[str]:
    """Lower-case, strip accents, drop stop-words, light Snowball stemming.

    Article numbers like 'l1234-9' are kept as single tokens so exact references match lexically.
    """
    text = unidecode(text).lower()
    text = re.sub(r"\b([lrd])\s?\.?\s?(\d)", r"\1\2", text)  # "L. 1234-9" → "l1234-9"
    tokens = re.findall(r"[lrd]?\d+(?:-\d+)*|[a-z]+", text)
    tokens = [t for t in tokens if t not in FRENCH_STOPWORDS and len(t) > 1 or t.isdigit()]
    st = _stemmer() if stem else None
    if st:
        tokens = [t if any(c.isdigit() for c in t) else st.stemWord(t) for t in tokens]
    return tokens


def element_text(el) -> str:
    """Plain text of an lxml element holding Légifrance HTML (<p>, <br/>, tables…)."""
    if el is None:
        return ""
    parts: list[str] = []

    def walk(node):
        tag = node.tag if isinstance(node.tag, str) else ""
        tag = tag.lower()
        if tag in {"br"}:
            parts.append("\n")
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child)
            if child.tail:
                parts.append(child.tail)
        if tag in {"p", "div", "tr", "li", "h1", "h2", "h3", "h4"}:
            parts.append("\n")
        elif tag in {"td", "th"}:
            parts.append(" | ")

    walk(el)
    txt = "".join(parts)
    txt = re.sub(r"[ \t\xa0]+", " ", txt)
    txt = re.sub(r" *\n *", "\n", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()
