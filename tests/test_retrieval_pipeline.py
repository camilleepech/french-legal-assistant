from legal_assistant.generation.prompts import DISCLAIMER
from legal_assistant.models import Chunk
from legal_assistant.pipeline import STRATEGIES
from legal_assistant.retrieval.retriever import RetrievalOptions


def test_index_contains_only_applicable_versions(store):
    assert store.count() == 5  # 3 travail + 2 civil in force; MODIFIE / ABROGE skipped
    assert [c.article_id for c in store.find_by_number("L1234-1")] == ["LEGIARTI900000000001"]


def test_reindex_replaces_and_deletes(settings, store):
    from legal_assistant.indexing import IndexStats, _flush

    from .conftest import FakeEmbedder

    store.delete_articles(["LEGIARTI900000000011"])
    assert store.find_by_number("144", "Code civil") == []
    c = store.find_by_number("1240")[0]
    _flush(store, FakeEmbedder(), [c], [], IndexStats())
    assert len(store.get_article(c.article_id)) == 1


def test_exact_lookup(assistant):
    res = assistant.retriever.retrieve("Que dit l'article 1240 du code civil ?")
    assert res[0].retriever == "exact"
    assert res[0].chunk.number == "1240"


def test_modes_find_relevant_article(assistant):
    q = "Quelle est la durée maximale de la période d'essai pour un cadre ?"
    for mode in ["dense", "sparse", "hybrid"]:
        res = assistant.retriever.retrieve(q, RetrievalOptions(mode=mode, top_k=3, rerank=False))
        assert "L1221-19" in [r.chunk.number for r in res], mode


def test_code_restriction(assistant):
    res = assistant.retriever.retrieve(
        "responsabilité dommage faute", RetrievalOptions(top_k=5, rerank=False, text_ids=["LEGITEXT000006070721"])
    )
    assert res and all(r.chunk.code_title == "Code civil" for r in res)


def test_answer_with_sources_footer(assistant):
    ans = assistant.answer([{"role": "user", "content": "Quel est le préavis de licenciement ?"}], "lexfr")
    assert ans.sources
    assert "Sources consultées" in ans.content
    assert "pas un conseil juridique" in ans.content
    assert ans.citations and not ans.unverified
    assert "✅" in ans.content


def test_unverified_citation_flagged(assistant):
    assistant.llm.complete = lambda m, **k: "Voir [Code du travail, art. L9999-99]."
    ans = assistant.answer([{"role": "user", "content": "préavis licenciement"}], "lexfr")
    assert [str(c) for c in ans.unverified] == ["Code du travail, art. L9999-99"]
    assert "à vérifier" in ans.content


def test_baseline_raw_llm_but_disclaimer_shown(assistant):
    ans = assistant.answer([{"role": "user", "content": "Bonjour"}], "lexfr-baseline")
    sent = assistant.llm.calls[-1]
    assert all(m["role"] != "system" for m in sent)
    assert ans.text == "Je ne sais pas." and not ans.sources
    # F8: the disclaimer is added by code, even to the raw-LLM baseline
    assert ans.content.startswith(ans.text) and ans.content.endswith(DISCLAIMER)
    assert "Sources consultées" not in ans.content


def test_prompt_mode_no_retrieval(assistant):
    ans = assistant.answer([{"role": "user", "content": "préavis"}], "lexfr-prompt")
    assert not ans.sources
    assert assistant.llm.calls[-1][0]["role"] == "system"


def test_openwebui_task_passthrough(assistant):
    p = assistant.prepare([{"role": "user", "content": "### Task:\nGenerate a title"}], "lexfr")
    assert p.passthrough and not p.sources
    assert assistant.footer(p, "x") == ""


def test_follow_up_uses_previous_question(assistant):
    msgs = [
        {"role": "user", "content": "Quelle est la durée maximale de la période d'essai ?"},
        {"role": "assistant", "content": "…\n\n---\nfooter"},
        {"role": "user", "content": "Et pour un cadre ?"},
    ]
    p = assistant.prepare(msgs, "lexfr")
    assert "période d'essai" in p.query
    assert all("footer" not in m["content"] for m in p.messages)


def test_all_strategies_run(assistant):
    for sid in STRATEGIES:
        assert assistant.answer([{"role": "user", "content": "durée légale du travail"}], sid).strategy == sid


def test_payload_roundtrip():
    c = Chunk("a#0", "a", "t", "Code civil", "1240", "VIGUEUR", "", "", "", "x", "x", "u")
    assert Chunk.from_payload({**c.to_payload(), "unknown": 1}) == c
