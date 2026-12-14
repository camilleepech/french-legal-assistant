import pytest

from eval.check_dataset import check_dataset, local_api_url, resolve_dataset

ARTICLES = {
    ("Code du travail", "L1221-19"): "1° Pour les ouvriers et les employés, de deux mois ; 3° Pour les cadres, de quatre mois.",
}


def fetch(code, number):
    text = ARTICLES.get((code, number))
    return [text] if text else []


def q(id_, refs, must_include=()):
    return {"id": id_, "expected_articles": [{"code": "Code du travail", "number": n} for n in refs],
            "must_include": list(must_include)}


def test_reports_expected_article_missing_from_index():
    report = check_dataset([q("t-1", ["L1221-19"]), q("t-2", ["L9999-1"])], fetch)
    assert report.missing == [("t-2", "Code du travail, art. L9999-1")]


def test_reports_must_include_facts_absent_from_gold_articles():
    questions = [q("t-1", ["L1221-19"], ["Quatre mois", "employes", "six mois"])]
    report = check_dataset(questions, fetch)
    assert report.unsupported == [("t-1", "six mois")]  # case and accents are ignored


def test_fact_with_alternatives_is_supported_when_one_wording_is_in_the_article():
    report = check_dataset([q("t-1", ["L1221-19"], ["4 mois|quatre mois", "6 mois|six mois"])], fetch)
    assert report.unsupported == [("t-1", "6 mois|six mois")]


def test_dataset_argument_is_a_file_name_inside_eval_datasets():
    assert resolve_dataset("questions.jsonl").parent.name == "datasets"
    with pytest.raises(ValueError):
        resolve_dataset("../../pyproject.toml")


def test_api_must_be_a_local_lexfr_api():
    assert local_api_url("http://localhost:8000") == "http://localhost:8000"
    assert local_api_url("http://lexfr-api:8000/") == "http://lexfr-api:8000"
    with pytest.raises(ValueError):
        local_api_url("http://169.254.169.254/latest")
