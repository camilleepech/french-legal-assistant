"""Cross-encoder reranking (CPU-friendly).

Default: `jinaai/jina-reranker-v2-base-multilingual` through **fastembed** (ONNX runtime, no PyTorch,
~1.5 GB RAM). Cost grows with text length: on the 4-vCPU VM, 30 full Code du travail articles take
11–20 s, 20 articles cut to 800 characters ~5 s (RERANK_MAX_CHARS, CANDIDATES_K).
Fallback: any sentence-transformers CrossEncoder (e.g. `BAAI/bge-reranker-v2-m3`) if
`sentence-transformers` is installed (heavier: needs torch).
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from ..models import RetrievedChunk

log = logging.getLogger(__name__)


def rerank_inputs(candidates: list[RetrievedChunk], max_chars: int) -> list[str]:
    """Texts scored by the cross-encoder: the head of each chunk (code/number/breadcrumb header first).
    max_chars <= 0 keeps full texts. The LLM still receives the full article."""
    texts = [c.chunk.chunk_text for c in candidates]
    return [t[:max_chars] for t in texts] if max_chars > 0 else texts


class Reranker:
    def __init__(self, model_name: str, max_chars: int = 0):
        self.model_name = model_name
        self.max_chars = max_chars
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
        scores = self.scores(query, rerank_inputs(candidates, self.max_chars))
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda x: x[1], reverse=True)
        return [RetrievedChunk(c.chunk, s, "rerank") for c, s in ranked[:top_k]]


@lru_cache(maxsize=2)
def get_reranker(model_name: str, max_chars: int = 0) -> Reranker:
    return Reranker(model_name, max_chars)
