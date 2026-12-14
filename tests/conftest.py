"""Test doubles: no Ollama, no Qdrant server, no network needed."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import pytest

from legal_assistant.config import Settings
from legal_assistant.indexing import index_dila
from legal_assistant.pipeline import Assistant
from legal_assistant.retrieval.retriever import Retriever
from legal_assistant.retrieval.store import QdrantStore
from legal_assistant.text import tokenize_fr

FIXTURES = Path(__file__).parent / "fixtures" / "legi"


class FakeEmbedder:
    """Deterministic hashed bag-of-stems: similar wording → similar vectors."""

    dim = 64

    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for tok in tokenize_fr(t):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                v[h % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class FakeLLM:
    """Answers by citing the first SOURCE it receives (or nothing when there is none)."""

    def __init__(self):
        self.calls = []

    def complete(self, messages, **kw):
        self.calls.append(messages)
        user = messages[-1]["content"]
        m = re.search(r"\[SOURCE 1\] \[([^\]]+)\]", user)
        if m:
            return f"Selon la règle applicable [{m.group(1)}], voici la réponse."
        return "Je ne sais pas."

    def stream(self, messages, **kw):
        text = self.complete(messages, **kw)
        for i in range(0, len(text), 10):
            yield text[i : i + 10]


class FakeReranker:
    """Puts candidates that literally contain the query's first stem first."""

    def rerank(self, query, candidates, top_k):
        return candidates[:top_k]


@pytest.fixture
def settings(tmp_path):
    s = Settings()
    s.embed_dim = FakeEmbedder.dim
    s.qdrant_url = ":memory:"
    s.data_dir = tmp_path
    s.codes = ["LEGITEXT000006072050", "LEGITEXT000006070721"]
    s.rerank = False
    return s


@pytest.fixture
def store(settings):
    st = QdrantStore(":memory:", "test")
    index_dila(FIXTURES, settings, st, FakeEmbedder(), settings.codes)
    return st


@pytest.fixture
def assistant(settings, store):
    retriever = Retriever(settings, store, FakeEmbedder(), reranker=FakeReranker())
    return Assistant(settings, retriever, FakeLLM())
