"""Cross-encoder reranking (CPU-friendly).

Default: the **int8** ONNX export of `jinaai/jina-reranker-v2-base-multilingual` through **fastembed**
(ONNX runtime, no PyTorch): about twice as fast as fp32 on the VM, with less RAM. Cost grows with the number
and length of candidates, hence CANDIDATES_K and RERANK_MAX_CHARS. Measurements: docs/05_deployment_proxmox.md §5.6.
Fallback: any sentence-transformers CrossEncoder (e.g. `BAAI/bge-reranker-v2-m3`) if
`sentence-transformers` is installed (heavier: needs torch).
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import NamedTuple

from ..models import RetrievedChunk

log = logging.getLogger(__name__)

class _OnnxFile(NamedTuple):
    repo: str  # Hugging Face repo
    model_file: str  # ONNX file inside the repo
    license: str


# ONNX files of known repos that fastembed does not list, by the alias used in RERANKER_MODEL
_CUSTOM_MODELS = {
    "jinaai/jina-reranker-v2-base-multilingual-int8": _OnnxFile(
        "jinaai/jina-reranker-v2-base-multilingual", "onnx/model_int8.onnx", "cc-by-nc-4.0"
    ),
}


def _register_custom(model_name: str) -> None:
    from fastembed.common.model_description import ModelSource
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    spec = _CUSTOM_MODELS.get(model_name)
    if spec is None or any(m["model"] == model_name for m in TextCrossEncoder.list_supported_models()):
        return
    TextCrossEncoder.add_custom_model(
        model=model_name, sources=ModelSource(hf=spec.repo), model_file=spec.model_file, license=spec.license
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
