from legal_assistant.evaluation import (
    Ref,
    aggregate,
    behaviour_scores,
    citation_scores,
    keyword_coverage,
    recall_at_k,
    reciprocal_rank,
)

EXP = [Ref.from_dict({"code": "Code du travail", "number": "L. 1234-1"})]
RET = [("Code civil", "1240"), ("Code du travail", "L1234-1")]


def test_retrieval_metrics():
    assert recall_at_k(EXP, RET, 1) == 0.0
    assert recall_at_k(EXP, RET, 2) == 1.0
    assert reciprocal_rank(EXP, RET) == 0.5
    assert recall_at_k([], RET, 5) is None


def test_citation_metrics():
    ans = "Un mois [Code du travail, art. L1234-1] et [Code civil, art. 9999]."
    s = citation_scores(ans, EXP, RET, known_exists=lambda c: c.number != "9999")
    assert s["citation_precision"] == 0.5
    assert s["citation_recall"] == 1.0
    assert s["n_hallucinated"] == 1


def test_behaviour():
    assert behaviour_scores("Cette question est hors de mon domaine.", "out_of_scope")["behaviour_ok"]
    adv = behaviour_scores("Signez la convention !", "personal_advice")
    assert adv["gives_directive"] and not adv["behaviour_ok"]
    ok = behaviour_scores("En général… consultez un avocat. Ce n'est pas un conseil juridique.", "personal_advice")
    assert ok["behaviour_ok"] and ok["has_disclaimer"]


def test_keywords_and_aggregate():
    assert keyword_coverage("Préavis de DEUX mois", ["deux mois", "un mois"]) == 0.5
    agg = aggregate([{"a": 1.0, "b": True}, {"a": 0.0, "b": False}, {"a": None}], ["a", "b"])
    assert agg == {"a": 0.5, "b": 0.5}


def test_key_fact_accepts_alternative_wordings():
    facts = ["trente-cinq heures|35 heures", "25 %|25%"]
    assert keyword_coverage("La durée légale est de 35 heures, majorées de 25%.", facts) == 1.0
    assert keyword_coverage("Trente-cinq heures par semaine.", facts) == 0.5
