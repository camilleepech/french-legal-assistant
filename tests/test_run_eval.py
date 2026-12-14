import argparse

from eval.run_eval import evaluate

from .test_api import client  # noqa: F401  (fixture)


def test_run_eval_end_to_end(client, tmp_path):  # noqa: F811
    args = argparse.Namespace(
        dataset="eval/datasets/questions.jsonl", split="dev", limit=2, models=["lexfr", "lexfr-baseline"],
        out=str(tmp_path), api="", api_key="", timeout=10, judge_model="", judge_url="", judge_key="",
    )
    out = evaluate(args, client=client)
    summary = (out / "summary.md").read_text()
    assert "recall@5" in summary and "lexfr-baseline" in summary
    assert len((out / "results.jsonl").read_text().splitlines()) == 4
