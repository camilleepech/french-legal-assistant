"""Runtime settings, read from environment variables (and an optional `.env` file).

Every experiment knob used during the course (top-k, reranking, hybrid search, model…) is here so
that strategies can be compared by changing configuration only, not code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional: python-dotenv
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _list(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default)
    return [x.strip() for x in raw.split(",") if x.strip()]


@dataclass
class Settings:
    # --- LLM (any OpenAI-compatible endpoint: Ollama, Mistral API, OpenAI, vLLM…) ---
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"))
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", "ollama"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "qwen2.5:3b"))
    llm_temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.1")))
    llm_max_tokens: int = field(default_factory=lambda: _int("LLM_MAX_TOKENS", 800))
    llm_timeout: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT", "600")))

    # --- Embeddings (must be bge-m3 if you use the pre-embedded AgentPublic dataset) ---
    embed_base_url: str = field(
        default_factory=lambda: os.getenv("EMBED_BASE_URL", os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"))
    )
    embed_api_key: str = field(default_factory=lambda: os.getenv("EMBED_API_KEY", os.getenv("LLM_API_KEY", "ollama")))
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "bge-m3"))
    embed_dim: int = field(default_factory=lambda: _int("EMBED_DIM", 1024))
    embed_batch_size: int = field(default_factory=lambda: _int("EMBED_BATCH_SIZE", 16))

    # --- Vector store ---
    qdrant_url: str = field(default_factory=lambda: os.getenv("QDRANT_URL", "http://localhost:6333"))
    qdrant_collection: str = field(default_factory=lambda: os.getenv("QDRANT_COLLECTION", "legi"))

    # --- Retrieval knobs ---
    retrieval_mode: str = field(default_factory=lambda: os.getenv("RETRIEVAL_MODE", "hybrid"))  # dense|sparse|hybrid
    candidates_k: int = field(default_factory=lambda: _int("CANDIDATES_K", 20))
    top_k: int = field(default_factory=lambda: _int("TOP_K", 6))
    rerank: bool = field(default_factory=lambda: _bool("RERANK", True))
    reranker_model: str = field(
        default_factory=lambda: os.getenv("RERANKER_MODEL", "jinaai/jina-reranker-v2-base-multilingual-int8")
    )
    # chars of each candidate scored by the reranker (0 = all): long articles make CPU reranking slow
    rerank_max_chars: int = field(default_factory=lambda: _int("RERANK_MAX_CHARS", 800))
    query_rewrite: bool = field(default_factory=lambda: _bool("QUERY_REWRITE", False))

    # --- Corpus scope ---
    codes: list[str] = field(
        default_factory=lambda: _list(
            "LEXFR_CODES",
            "LEGITEXT000006072050,LEGITEXT000006070721,LEGITEXT000006069565,LEGITEXT000006069577",
        )
    )
    include_future_versions: bool = field(default_factory=lambda: _bool("INCLUDE_FUTURE_VERSIONS", True))
    max_chunk_chars: int = field(default_factory=lambda: _int("MAX_CHUNK_CHARS", 2500))

    # --- Paths & API ---
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", "data")))
    api_key: str = field(default_factory=lambda: os.getenv("LEXFR_API_KEY", ""))  # empty = no auth
    admin_token: str = field(default_factory=lambda: os.getenv("LEXFR_ADMIN_TOKEN", "change-me"))
    dila_base_url: str = field(
        default_factory=lambda: os.getenv("DILA_BASE_URL", "https://echanges.dila.gouv.fr/OPENDATA/LEGI/")
    )

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def state_file(self) -> Path:
        return self.data_dir / "state.json"


def get_settings() -> Settings:
    return Settings()
