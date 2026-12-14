"""Qdrant vector store: one collection, a named dense vector + a BM25 sparse vector per chunk."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from ..models import Chunk, RetrievedChunk
from .sparse import doc_sparse, query_sparse

log = logging.getLogger(__name__)

DENSE = "dense"
SPARSE = "bm25"
INDEXED_FIELDS = {
    "article_id": qm.PayloadSchemaType.KEYWORD,
    "text_id": qm.PayloadSchemaType.KEYWORD,
    "code_title": qm.PayloadSchemaType.KEYWORD,
    "number": qm.PayloadSchemaType.KEYWORD,
    "status": qm.PayloadSchemaType.KEYWORD,
}


class QdrantStore:
    def __init__(self, url: str, collection: str, client: QdrantClient | None = None):
        if client is not None:
            self.client = client
        elif url == ":memory:":
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(url=url, timeout=120)
        self.collection = collection

    # ---- admin -----------------------------------------------------------------------------
    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def ensure_collection(self, dim: int, recreate: bool = False) -> None:
        if recreate and self.exists():
            self.client.delete_collection(self.collection)
        if self.exists():
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={DENSE: qm.VectorParams(size=dim, distance=qm.Distance.COSINE, on_disk=True)},
            sparse_vectors_config={SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
            # int8 quantisation kept in RAM: ~4x less memory, needed for big corpora on a small VM
            quantization_config=qm.ScalarQuantization(
                scalar=qm.ScalarQuantizationConfig(type=qm.ScalarType.INT8, always_ram=True)
            ),
        )
        for field, schema in INDEXED_FIELDS.items():
            self.client.create_payload_index(self.collection, field_name=field, field_schema=schema)
        log.info("Created collection %s (dim=%d)", self.collection, dim)

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count if self.exists() else 0

    # ---- write -----------------------------------------------------------------------------
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        points = []
        for chunk, vec in zip(chunks, vectors, strict=True):
            idx, val = doc_sparse(chunk.chunk_text)
            points.append(
                qm.PointStruct(
                    id=chunk.point_id,
                    vector={DENSE: list(vec), SPARSE: qm.SparseVector(indices=idx, values=val)},
                    payload=chunk.to_payload(),
                )
            )
        if points:
            self.client.upsert(self.collection, points=points, wait=True)

    def delete_articles(self, article_ids: Sequence[str]) -> None:
        if not article_ids or not self.exists():
            return
        self.client.delete(
            self.collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(must=[qm.FieldCondition(key="article_id", match=qm.MatchAny(any=list(article_ids)))])
            ),
            wait=True,
        )

    # ---- read ------------------------------------------------------------------------------
    @staticmethod
    def _filter(text_ids: Sequence[str] | None) -> qm.Filter | None:
        if not text_ids:
            return None
        return qm.Filter(must=[qm.FieldCondition(key="text_id", match=qm.MatchAny(any=list(text_ids)))])

    @staticmethod
    def _to_results(points, retriever: str) -> list[RetrievedChunk]:
        return [RetrievedChunk(Chunk.from_payload(p.payload), float(p.score), retriever) for p in points]

    def search(
        self,
        query_text: str,
        query_vector: Sequence[float] | None,
        mode: str = "hybrid",
        limit: int = 30,
        text_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        flt = self._filter(text_ids)
        idx, val = query_sparse(query_text)
        sparse_q = qm.SparseVector(indices=idx, values=val)
        if mode == "dense" or (mode == "hybrid" and not idx):
            res = self.client.query_points(
                self.collection, query=list(query_vector), using=DENSE, limit=limit, query_filter=flt, with_payload=True
            )
            return self._to_results(res.points, "dense")
        if mode == "sparse":
            if not idx:
                return []
            res = self.client.query_points(
                self.collection, query=sparse_q, using=SPARSE, limit=limit, query_filter=flt, with_payload=True
            )
            return self._to_results(res.points, "sparse")
        # hybrid: reciprocal rank fusion of dense + BM25 candidates, done inside Qdrant
        res = self.client.query_points(
            self.collection,
            prefetch=[
                qm.Prefetch(query=list(query_vector), using=DENSE, limit=limit, filter=flt),
                qm.Prefetch(query=sparse_q, using=SPARSE, limit=limit, filter=flt),
            ],
            query=qm.FusionQuery(fusion=qm.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return self._to_results(res.points, "hybrid")

    def find_by_number(self, number: str, code_title: str | None = None, limit: int = 5) -> list[Chunk]:
        must = [qm.FieldCondition(key="number", match=qm.MatchValue(value=number))]
        if code_title:
            must.append(qm.FieldCondition(key="code_title", match=qm.MatchValue(value=code_title)))
        points, _ = self.client.scroll(
            self.collection, scroll_filter=qm.Filter(must=must), limit=limit, with_payload=True
        )
        chunks = [Chunk.from_payload(p.payload) for p in points]
        return sorted(chunks, key=lambda c: (c.code_title, c.chunk_index))

    def get_article(self, article_id: str) -> list[Chunk]:
        points, _ = self.client.scroll(
            self.collection,
            scroll_filter=qm.Filter(must=[qm.FieldCondition(key="article_id", match=qm.MatchValue(value=article_id))]),
            limit=50,
            with_payload=True,
        )
        return sorted((Chunk.from_payload(p.payload) for p in points), key=lambda c: c.chunk_index)

    def iter_all(self, batch: int = 256):
        offset = None
        while True:
            points, offset = self.client.scroll(self.collection, limit=batch, offset=offset, with_payload=True)
            for p in points:
                yield Chunk.from_payload(p.payload)
            if offset is None:
                break
