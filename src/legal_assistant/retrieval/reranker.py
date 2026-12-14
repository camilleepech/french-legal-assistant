"""Cross-encoder reranking (CPU-friendly).

Default: the **int8** ONNX export of `jinaai/jina-reranker-v2-base-multilingual` through **fastembed**
(ONNX runtime, no PyTorch). Measured on the 4-vCPU VM, 20 Code du travail candidates cut to 800 characters:
int8 2.6 s / +0.8 GB RAM, fp32 5.6 s / +1.15 GB, same top-1 on 6/6 questions. Cost grows with text length
(30 full articles in fp32: 11–20 s), hence RERANK_MAX_CHARS and CANDIDATES_K.
Fallback: any sentence-transformers CrossEncoder (e.g. `BAAI/bge-reranker-v2-m3`) if
`sentence-transformers` is installed (heavier: needs torch).
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from ..models import RetrievedChunk

log = logging.getLogger(__name__)

# ONNX files of known repos that fastembed does not list: alias -> (HF repo, file inside the repo)
CUSTOM_MODELS = {
    "jinaai/jina-reranker-v2-base-multilingual-int8": ("jinaai/jina-reranker-v2-base-multilingual", "onnx/model_int8.onnx"),
}


def _register_custom(model_name: str) -> None:
    from fastembed.common.model_description import ModelSource
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    if model_name not in CUSTOM_MODELS:
        return
    if any(m["model"] == model_name for m in TextCrossEncoder.list_supported_models()):
        return
    repo, model_file = CUSTOM_MODELS[model_name]
    TextCrossEncoder.add_custom_model(
        model=model_name, sources=ModelSource(hf=repo), model_file=model_file, license="cc-by-nc-4.0"
    )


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

            _register_custom(model_name)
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
