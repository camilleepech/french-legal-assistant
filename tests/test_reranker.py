from legal_assistant.models import Chunk, RetrievedChunk
from legal_assistant.retrieval.reranker import rerank_inputs


def _cand(chunk_text: str) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id="A#0", article_id="A", text_id="T", code_title="Code du travail", number="L1",
        status="VIGUEUR", start_date="", end_date="", breadcrumb="", text=chunk_text,
        chunk_text=chunk_text, url="",
    )
    return RetrievedChunk(chunk, 0.5, "hybrid")


def test_long_articles_are_cut_before_reranking():
    # cross-encoder cost grows with text length: on CPU, only the head of long articles is scored
    cands = [_cand("Code du travail - Article L1\n" + "x" * 3000), _cand("court")]
    docs = rerank_inputs(cands, max_chars=800)
    assert [len(d) for d in docs] == [800, 5]
    assert docs[0].startswith("Code du travail - Article L1\n")


def test_no_cut_when_max_chars_is_zero():
    cands = [_cand("y" * 3000)]
    assert rerank_inputs(cands, max_chars=0) == ["y" * 3000]
