"""Core data records shared by ingestion, indexing, retrieval and evaluation."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field

LEGIFRANCE_ARTICLE_URL = "https://www.legifrance.gouv.fr/codes/article_lc/{id}"
LEGIFRANCE_LODA_URL = "https://www.legifrance.gouv.fr/loda/article_lc/{id}"

_POINT_NS = uuid.UUID("6f1b2a1e-5f0c-4c7a-9d0e-1e9b8d6a0c11")


@dataclass
class Article:
    """One version of one article, as found in LEGI."""

    article_id: str  # LEGIARTI…  (identifies a *version* of an article)
    text_id: str  # LEGITEXT…  (the code / law it belongs to)
    code_title: str  # "Code du travail"
    number: str  # "L1221-19" (normalised, see text.normalize_article_number)
    status: str  # VIGUEUR, VIGUEUR_DIFF, ABROGE_DIFF, MODIFIE, ABROGE…
    start_date: str  # YYYY-MM-DD
    end_date: str  # YYYY-MM-DD (2999-01-01 = open-ended)
    breadcrumb: list[str] = field(default_factory=list)  # ["Partie législative", "Livre II", …]
    text: str = ""
    nota: str = ""
    nature: str = "CODE"

    @property
    def url(self) -> str:
        tpl = LEGIFRANCE_ARTICLE_URL if self.nature.upper() == "CODE" else LEGIFRANCE_LODA_URL
        return tpl.format(id=self.article_id)


@dataclass
class Chunk:
    """The unit that is embedded, indexed and retrieved."""

    chunk_id: str  # f"{article_id}#{chunk_index}"
    article_id: str
    text_id: str
    code_title: str
    number: str
    status: str
    start_date: str
    end_date: str
    breadcrumb: str
    text: str  # what is shown to the LLM / user
    chunk_text: str  # what is embedded / BM25-indexed (header + text)
    url: str
    source: str = "dila-xml"  # dila-xml | agentpublic
    chunk_index: int = 0

    @property
    def point_id(self) -> str:
        return str(uuid.uuid5(_POINT_NS, self.chunk_id))

    @property
    def citation(self) -> str:
        return f"{self.code_title}, art. {self.number}"

    def to_payload(self) -> dict:
        return asdict(self)

    @classmethod
    def from_payload(cls, payload: dict) -> Chunk:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    retriever: str = "hybrid"  # exact|dense|sparse|hybrid|rerank
