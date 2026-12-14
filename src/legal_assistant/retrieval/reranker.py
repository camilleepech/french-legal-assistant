"""Cross-encoder reranking (CPU-friendly).

Default: `jinaai/jina-reranker-v2-base-multilingual` through **fastembed** (ONNX runtime, no PyTorch,
~1 GB RAM) — good French quality at a CPU cost of roughly 1–3 s for 30 candidates.
Fallback: any sentence-transformers CrossEncoder (e.g. `BAAI/bge-reranker-v2-m3`) if
`sentence-transformers` is installed (heavier: needs torch).
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from ..models import RetrievedChunk

log = logging.getLogger(__name__)


class Reranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._backend = None
        self._model = None
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=model_name, cache_dir=os.getenv("FASTEMBED_CACHE_PATH"))
            self._backend = "fastembed"
        except Exception as e:  # model not supported by fastembed or package missing
            log.info("fastembed unavailable for %s (%s); trying sentence-transformers", model_name, e)
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(model_name, max_length=1024)
            self._backend = "sentence-transformers"
        log.info("Reranker %s loaded with %s", model_name, self._backend)

    def scores(self, query: str, docs: list[str]) -> list[float]:
        if not docs:
            return []
        if self._backend == "fastembed":
            return [float(s) for s in self._model.rerank(query, docs)]
        return [float(s) for s in self._model.predict([(query, d) for d in docs])]

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        scores = self.scores(query, [c.chunk.chunk_text for c in candidates])
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda x: x[1], reverse=True)
        return [RetrievedChunk(c.chunk, s, "rerank") for c, s in ranked[:top_k]]


@lru_cache(maxsize=2)
def get_reranker(model_name: str) -> Reranker:
    return Reranker(model_name)
