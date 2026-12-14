"""Wire concrete components together from settings (one place to swap implementations)."""

from __future__ import annotations

from functools import lru_cache

from .config import Settings, get_settings
from .generation.llm import OpenAIChat
from .pipeline import Assistant
from .retrieval.embeddings import OpenAIEmbedder
from .retrieval.retriever import Retriever
from .retrieval.store import QdrantStore


def build_store(settings: Settings) -> QdrantStore:
    return QdrantStore(settings.qdrant_url, settings.qdrant_collection)


def build_assistant(settings: Settings | None = None) -> Assistant:
    settings = settings or get_settings()
    store = build_store(settings)
    retriever = Retriever(settings, store, OpenAIEmbedder(settings))
    return Assistant(settings, retriever, OpenAIChat(settings))


@lru_cache(maxsize=1)
def default_assistant() -> Assistant:
    return build_assistant()
