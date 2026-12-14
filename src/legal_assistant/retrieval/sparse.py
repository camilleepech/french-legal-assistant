"""BM25 as Qdrant sparse vectors.

Documents store BM25 term-frequency saturation; Qdrant applies the IDF part server-side
(`Modifier.IDF`), so the dot product of query × document equals the classic BM25 score.
Lexical matching matters a lot in law: exact article numbers ("L1234-9"), technical terms
("préavis", "rupture conventionnelle") and Latin phrases are often better matched lexically
than semantically.
"""

from __future__ import annotations

import zlib
from collections import Counter

from ..text import tokenize_fr

K1 = 1.2
B = 0.75
AVG_DOC_LEN = 120.0  # tokens; a rough average for legal articles after stop-word removal


def _token_id(token: str) -> int:
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


def _to_sparse(weights: dict[int, float]) -> tuple[list[int], list[float]]:
    items = sorted(weights.items())
    return [i for i, _ in items], [w for _, w in items]


def doc_sparse(text: str) -> tuple[list[int], list[float]]:
    tokens = tokenize_fr(text)
    if not tokens:
        return [], []
    dl = len(tokens)
    weights: dict[int, float] = {}
    for tok, tf in Counter(tokens).items():
        tid = _token_id(tok)
        w = tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl / AVG_DOC_LEN))
        weights[tid] = weights.get(tid, 0.0) + w
    return _to_sparse(weights)


def query_sparse(text: str) -> tuple[list[int], list[float]]:
    weights: dict[int, float] = {}
    for tok in set(tokenize_fr(text)):
        weights[_token_id(tok)] = 1.0
    return _to_sparse(weights)
