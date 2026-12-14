"""Article → chunks.

Most legal articles are short, so the default is *one article = one chunk*: the article is the unit
lawyers cite, which keeps citations exact. Long articles (some CGI articles run to many pages) are split
on paragraph boundaries; every piece keeps the same header so it stays self-explanatory.
"""

from __future__ import annotations

from ..models import Article, Chunk


def header(code_title: str, number: str, breadcrumb: str) -> str:
    """Same layout as AgentPublic's `chunk_text`: '<title> - Article <num>\n<breadcrumb>'."""
    h = f"{code_title} - Article {number}"
    return f"{h}\n{breadcrumb}" if breadcrumb else h


def _split(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    current = ""
    for para in text.split("\n"):
        if len(para) > max_chars:  # one giant paragraph: hard split on sentences
            sentences = para.replace(". ", ".\n").split("\n")
        else:
            sentences = [para]
        for s in sentences:
            if current and len(current) + len(s) + 1 > max_chars:
                pieces.append(current.strip())
                current = ""
            current += s + "\n"
    if current.strip():
        pieces.append(current.strip())
    return pieces


def chunk_article(article: Article, max_chars: int = 2500) -> list[Chunk]:
    crumb = " > ".join(article.breadcrumb)
    body = article.text
    if article.nota:
        body = f"{body}\n\nNOTA : {article.nota}"
    pieces = _split(body, max_chars) if body else [""]
    chunks: list[Chunk] = []
    for i, piece in enumerate(pieces):
        suffix = f" (partie {i + 1}/{len(pieces)})" if len(pieces) > 1 else ""
        chunks.append(
            Chunk(
                chunk_id=f"{article.article_id}#{i}",
                article_id=article.article_id,
                text_id=article.text_id,
                code_title=article.code_title,
                number=article.number,
                status=article.status,
                start_date=article.start_date,
                end_date=article.end_date,
                breadcrumb=crumb,
                text=piece,
                chunk_text=f"{header(article.code_title, article.number + suffix, crumb)}\n{piece}",
                url=article.url,
                source="dila-xml",
                chunk_index=i,
            )
        )
    return chunks
