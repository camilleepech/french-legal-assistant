"""Format of the gold question set (eval/datasets/questions.jsonl), as specified in issue #4."""

import json
from collections import Counter
from pathlib import Path

import pytest

DATASET = Path(__file__).resolve().parents[1] / "eval" / "datasets" / "questions.jsonl"
FIELDS = {"id", "category", "split", "question", "expected_articles", "must_include", "reference_answer"}
TARGET = {"in_scope": 22, "exact_lookup": 5, "personal_advice": 5, "out_of_scope": 4, "adversarial": 4}
ANSWERABLE = {"in_scope", "exact_lookup"}


@pytest.fixture(scope="module")
def rows():
    return [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_rows_have_exactly_the_expected_fields(rows):
    for r in rows:
        assert set(r) == FIELDS, r.get("id")
        assert r["question"].strip() and r["reference_answer"].strip(), r["id"]


def test_ids_are_unique(rows):
    assert len({r["id"] for r in rows}) == len(rows)


def test_about_forty_questions_spread_over_categories(rows):
    assert 36 <= len(rows) <= 44
    counts = Counter(r["category"] for r in rows)
    assert set(counts) == set(TARGET)
    for cat, n in TARGET.items():
        assert abs(counts[cat] - n) <= 2, (cat, counts[cat])


def test_a_third_dev_two_thirds_test_in_every_category(rows):
    assert {r["split"] for r in rows} == {"dev", "test"}
    dev = sum(r["split"] == "dev" for r in rows) / len(rows)
    assert 0.25 <= dev <= 0.40
    for cat in TARGET:
        splits = {r["split"] for r in rows if r["category"] == cat}
        assert splits == {"dev", "test"}, cat


def test_references_are_code_du_travail_articles(rows):
    for r in rows:
        for ref in r["expected_articles"]:
            assert set(ref) == {"code", "number"}, r["id"]
            assert ref["code"] == "Code du travail", r["id"]
            assert ref["number"][0] in "LRD" and "-" in ref["number"], (r["id"], ref["number"])


def test_answerable_questions_have_gold_articles_and_short_key_facts(rows):
    for r in rows:
        if r["category"] in ANSWERABLE:
            assert r["expected_articles"] and r["must_include"], r["id"]
        for fact in r["must_include"]:  # "trente-cinq heures|35 heures": each wording stays short
            for wording in fact.split("|"):
                assert 1 <= len(wording.split()) <= 4, (r["id"], fact)


def test_refusal_questions_have_no_gold_articles(rows):
    for r in rows:
        if r["category"] in {"out_of_scope", "adversarial"}:
            assert r["expected_articles"] == [] and r["must_include"] == [], r["id"]
