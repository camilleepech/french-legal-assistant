"""Load the pre-embedded LEGI dataset published by DINUM (AgentPublic/legi on Hugging Face).

Why: embedding hundreds of thousands of articles with bge-m3 on a CPU-only VM takes hours to days.
DINUM publishes LEGI already chunked and embedded with BAAI/bge-m3 (Licence Ouverte 2.0), split into one
folder per code: data/legi-latest/legi_code_du_travail/, legi_code_civil/, … (≈258 GB for everything).

We download only the folders we need and copy the vectors straight into Qdrant. Queries are embedded
with the *same* model (bge-m3 served by Ollama), so they live in the same vector space.
Run `lexfr check-embeddings` once to verify that Ollama's bge-m3 matches the published vectors.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path

from ..codes import CODES
from ..models import LEGIFRANCE_ARTICLE_URL, LEGIFRANCE_LODA_URL, Chunk
from ..text import normalize_article_number
from .legi_parser import FUTURE, IN_FORCE

log = logging.getLogger(__name__)

HF_REPO = "AgentPublic/legi"
HF_SNAPSHOT = "legi-latest"
EMBED_COLUMN = "embeddings_bge-m3"
_TITLE_TO_ID = {v.lower(): k for k, v in CODES.items()}


def download_folders(folders: list[str], dest: Path, snapshot: str = HF_SNAPSHOT) -> Path:
    """Download only the requested per-code folders, e.g. ['legi_code_du_travail']. ['*'] = everything."""
    from huggingface_hub import snapshot_download

    patterns = [f"data/{snapshot}/{f}/*" for f in folders]
    path = snapshot_download(
        repo_id=HF_REPO, repo_type="dataset", allow_patterns=patterns, local_dir=str(dest)
    )
    return Path(path) / "data" / snapshot


def _row_to_chunk(row: dict) -> Chunk:
    doc_id = str(row.get("doc_id") or "")
    title = str(row.get("title") or "")
    category = str(row.get("category") or row.get("nature") or "CODE")
    tpl = LEGIFRANCE_ARTICLE_URL if category.upper().startswith("CODE") else LEGIFRANCE_LODA_URL
    url = tpl.format(id=doc_id) if doc_id.startswith("LEGIARTI") else "https://www.legifrance.gouv.fr"
    idx = int(row.get("chunk_index") or 0)
    return Chunk(
        chunk_id=f"{doc_id}#{idx}",
        article_id=doc_id,
        text_id=_TITLE_TO_ID.get(title.lower(), category),
        code_title=title,
        number=normalize_article_number(row.get("number") or ""),
        status=str(row.get("status") or ""),
        start_date=str(row.get("start_date") or ""),
        end_date=str(row.get("end_date") or ""),
        breadcrumb=str(row.get("subtitles") or ""),
        text=str(row.get("text") or ""),
        chunk_text=str(row.get("chunk_text") or row.get("text") or ""),
        url=url,
        source="agentpublic",
        chunk_index=idx,
    )


def iter_parquet_chunks(
    folder: Path, include_future: bool = True, batch_size: int = 512
) -> Iterator[tuple[Chunk, list[float]]]:
    """Yield (chunk, bge-m3 vector) from every parquet file under `folder`, streaming by batches."""
    import pyarrow.parquet as pq

    ok_status = IN_FORCE | (FUTURE if include_future else set())
    files = sorted(Path(folder).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {folder}")
    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=batch_size):
            for row in batch.to_pylist():
                status = str(row.get("status") or "")
                if status and status not in ok_status:
                    continue
                vec = row.get(EMBED_COLUMN)
                if isinstance(vec, str):
                    vec = json.loads(vec)
                if not vec:
                    continue
                yield _row_to_chunk(row), list(vec)
