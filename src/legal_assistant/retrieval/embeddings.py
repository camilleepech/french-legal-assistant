"""Dense embeddings through any OpenAI-compatible `/v1/embeddings` endpoint (Ollama by default).

Default model: bge-m3 (multilingual, 1024 dims, 8k context, strong on French), served by Ollama:
    docker compose exec ollama ollama pull bge-m3
"""

from __future__ import annotations

import math
from typing import Protocol

from ..config import Settings


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class OpenAIEmbedder:
    def __init__(self, settings: Settings):
        from openai import OpenAI

        self.client = OpenAI(base_url=settings.embed_base_url, api_key=settings.embed_api_key, timeout=600)
        self.model = settings.embed_model
        self.dim = settings.embed_dim
        self.batch_size = settings.embed_batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t[:8000] for t in texts[i : i + self.batch_size]]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            out.extend(_normalize(d.embedding) for d in sorted(resp.data, key=lambda d: d.index))
        return out
