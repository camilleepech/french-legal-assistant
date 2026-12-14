"""Retrieval pipeline: exact article lookup → hybrid search → (optional) reranking."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ..codes import find_code_in_text
from ..config import Settings
from ..models import RetrievedChunk
from ..text import extract_article_mentions
from .embeddings import Embedder
from .store import QdrantStore

log = logging.getLogger(__name__)


@dataclass
class RetrievalOptions:
    mode: str = "hybrid"  # dense | sparse | hybrid
    candidates_k: int = 20
    top_k: int = 6
    rerank: bool = True
    text_ids: list[str] | None = None  # restrict to some codes


class Retriever:
    def __init__(self, settings: Settings, store: QdrantStore, embedder: Embedder, reranker=None):
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self._reranker = reranker

    @property
    def reranker(self):
        if self._reranker is None:
            from .reranker import get_reranker

            self._reranker = get_reranker(self.settings.reranker_model, self.settings.rerank_max_chars)
        return self._reranker

    def default_options(self) -> RetrievalOptions:
        s = self.settings
        return RetrievalOptions(s.retrieval_mode, s.candidates_k, s.top_k, s.rerank)

    def exact_matches(self, query: str) -> list[RetrievedChunk]:
        """'Que dit l'article L1152-1 du Code du travail ?' → fetch that article directly."""
        numbers = extract_article_mentions(query)
        if not numbers:
            return []
        code = find_code_in_text(query)
        out: list[RetrievedChunk] = []
        for num in numbers[:3]:
            for chunk in self.store.find_by_number(num, code):
                out.append(RetrievedChunk(chunk, 1.0, "exact"))
        return out

    def retrieve(self, query: str, opts: RetrievalOptions | None = None) -> list[RetrievedChunk]:
        opts = opts or self.default_options()
        exact = self.exact_matches(query)
        vector = self.embedder.embed([query])[0] if opts.mode != "sparse" else None
        candidates = self.store.search(query, vector, opts.mode, opts.candidates_k, opts.text_ids)

        seen = {r.chunk.chunk_id for r in exact}
        candidates = [c for c in candidates if c.chunk.chunk_id not in seen]
        if opts.rerank and candidates:
            try:
                candidates = self.reranker.rerank(query, candidates, opts.top_k)
            except Exception as e:  # never fail a user request because the reranker is unavailable
                log.warning("Reranking disabled: %s", e)
        results = exact + candidates
        return results[: max(opts.top_k, len(exact))]
