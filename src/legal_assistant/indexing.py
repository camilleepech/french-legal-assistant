"""Build and update the Qdrant index from DILA XML archives or the pre-embedded AgentPublic parquet."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from .codes import CODES, slugify
from .config import Settings
from .ingest import download, legi_parser
from .ingest.chunking import chunk_article
from .models import Chunk
from .retrieval.embeddings import Embedder
from .retrieval.store import QdrantStore

log = logging.getLogger(__name__)


@dataclass
class IndexStats:
    articles_seen: int = 0
    chunks_indexed: int = 0
    articles_deleted: int = 0
    archives: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"articles seen={self.articles_seen}, chunks indexed={self.chunks_indexed}, "
            f"article versions removed={self.articles_deleted}, archives={self.archives or '-'}"
        )


def _flush(store: QdrantStore, embedder: Embedder, chunks: list[Chunk], deletes: list[str], stats: IndexStats):
    if deletes:
        store.delete_articles(deletes)
        stats.articles_deleted += len(deletes)
        deletes.clear()
    if chunks:
        # re-indexing an article replaces *all* its previous chunks (chunk count may have changed)
        store.delete_articles(sorted({c.article_id for c in chunks}))
        vectors = embedder.embed([c.chunk_text for c in chunks])
        store.upsert(chunks, vectors)
        stats.chunks_indexed += len(chunks)
        chunks.clear()


def index_dila(
    source: str | Path,
    settings: Settings,
    store: QdrantStore,
    embedder: Embedder,
    codes: Iterable[str] | None = None,
    batch_size: int = 64,
    stats: IndexStats | None = None,
) -> IndexStats:
    """Index a LEGI archive or extracted folder. In-force versions are upserted, others are deleted."""
    stats = stats or IndexStats()
    store.ensure_collection(embedder.dim)
    pending: list[Chunk] = []
    deletes: list[str] = []
    for art in tqdm(legi_parser.iter_articles(source, codes), desc=f"LEGI {Path(source).name}", unit=" art"):
        stats.articles_seen += 1
        if legi_parser.is_applicable(art, settings.include_future_versions):
            pending.extend(chunk_article(art, settings.max_chunk_chars))
        else:
            deletes.append(art.article_id)
        if len(pending) >= batch_size or len(deletes) >= 1000:
            _flush(store, embedder, pending, deletes, stats)
    _flush(store, embedder, pending, deletes, stats)
    if Path(source).is_file():
        removed = legi_parser.read_deletions_from_tar(source)
        if removed:
            store.delete_articles(removed)
            stats.articles_deleted += len(removed)
    stats.archives.append(Path(source).name)
    return stats


def index_agentpublic(
    folder: str | Path, settings: Settings, store: QdrantStore, batch_size: int = 256
) -> IndexStats:
    """Copy pre-computed bge-m3 vectors from AgentPublic parquet files into Qdrant (no embedding needed)."""
    from .ingest.hf_loader import iter_parquet_chunks

    stats = IndexStats()
    store.ensure_collection(settings.embed_dim)
    chunks: list[Chunk] = []
    vectors: list[list[float]] = []
    for chunk, vec in tqdm(iter_parquet_chunks(Path(folder), settings.include_future_versions), unit=" chunk"):
        if len(vec) != settings.embed_dim:
            raise ValueError(f"Vector dim {len(vec)} != EMBED_DIM {settings.embed_dim}")
        chunks.append(chunk)
        vectors.append(vec)
        if len(chunks) >= batch_size:
            store.upsert(chunks, vectors)
            stats.chunks_indexed += len(chunks)
            chunks, vectors = [], []
    if chunks:
        store.upsert(chunks, vectors)
        stats.chunks_indexed += len(chunks)
    stats.archives.append(str(folder))
    return stats


def update_from_dila(settings: Settings, store: QdrantStore, embedder: Embedder, bootstrap: bool = False) -> IndexStats:
    """Apply every daily LEGI archive published since the last run (what n8n triggers every night).

    bootstrap=True downloads and indexes the latest full snapshot first (several GB, long on CPU).
    """
    state = download.load_state(settings.state_file)
    stats = IndexStats()
    if "last_archive_ts" not in state:
        if not bootstrap:
            raise RuntimeError(
                "No update state yet. Run `lexfr bootstrap` (full DILA dump) or `lexfr load-hf` "
                "followed by `lexfr set-state <YYYYMMDD-HHMMSS>` first."
            )
        path, ts = download.download_latest_global(settings.dila_base_url, settings.raw_dir)
        index_dila(path, settings, store, embedder, settings.codes, stats=stats)
        state["last_archive_ts"] = ts
        download.save_state(settings.state_file, state)

    for name, ts in download.dailies_after(settings.dila_base_url, state["last_archive_ts"]):
        path = download.download_file(settings.dila_base_url + name, settings.raw_dir / "daily" / name)
        index_dila(path, settings, store, embedder, settings.codes, stats=stats)
        state["last_archive_ts"] = ts
        state["last_update"] = datetime.now(timezone.utc).isoformat()
        download.save_state(settings.state_file, state)
        path.unlink(missing_ok=True)  # dailies are small but add up
    return stats


def export_markdown(store: QdrantStore, out_dir: Path, articles_per_file: int = 300) -> list[Path]:
    """Dump the index as Markdown files, to load into an Open WebUI *Knowledge* collection
    (lets you compare Open WebUI's built-in RAG with ours)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_code: dict[str, list[Chunk]] = {}
    for c in store.iter_all():
        by_code.setdefault(c.code_title, []).append(c)
    files: list[Path] = []
    for code, chunks in by_code.items():
        chunks.sort(key=lambda c: (_num_key(c.number), c.chunk_index))
        for part in range(0, len(chunks), articles_per_file):
            sl = chunks[part : part + articles_per_file]
            path = out_dir / f"{slugify(code)}_{part // articles_per_file + 1:03d}.md"
            lines = [f"# {code}\n"]
            for c in sl:
                lines.append(f"## {code} — Article {c.number}\n\n*{c.breadcrumb}*\n\nSource : {c.url}\n\n{c.text}\n")
            path.write_text("\n".join(lines), encoding="utf-8")
            files.append(path)
    return files


def _num_key(number: str):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", number)]


def describe_codes(codes: Iterable[str]) -> str:
    return ", ".join(f"{CODES.get(c, c)} ({c})" for c in codes)
