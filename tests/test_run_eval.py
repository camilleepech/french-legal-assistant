import argparse
import json
import re
import time

import httpx

from eval.run_eval import evaluate

from .test_api import client  # noqa: F401  (fixture)


def make_args(tmp_path, limit=2, models=("lexfr", "lexfr-baseline")):
    return argparse.Namespace(
        dataset="eval/datasets/questions.jsonl", split="dev", limit=limit, models=list(models),
        out=str(tmp_path), api="", api_key="", timeout=10, judge_model="", judge_url="", judge_key="",
    )


class ScriptedClient:
    """Wraps the test client: the n-th chat call sleeps or times out, as scripted."""

    def __init__(self, inner, script):
        self.inner, self.script, self.calls = inner, script, 0

    def post(self, url, **kw):
        step = self.script[self.calls] if self.calls < len(self.script) else 0
        self.calls += 1
        if step == "timeout":
            raise httpx.ReadTimeout("scripted timeout")
        time.sleep(step)
        return self.inner.post(url, **kw)

    def get(self, url, **kw):
        return self.inner.get(url, **kw)


def summary_value(summary: str, metric: str) -> str:
    m = re.search(rf"^\| {re.escape(metric)} \| ([^|]+) \|", summary, re.M)
    assert m, f"{metric} missing from summary"
    return m.group(1).strip()


def test_run_eval_end_to_end(client, tmp_path):  # noqa: F811
    out = evaluate(make_args(tmp_path), client=client)
    summary = (out / "summary.md").read_text()
    assert "recall@5" in summary and "lexfr-baseline" in summary
    assert len((out / "results.jsonl").read_text().splitlines()) == 4


def test_summary_reports_median_latency_not_mean(client, tmp_path):  # noqa: F811
    # three calls: 0 s, 0 s, 0.6 s -> median ~0, mean ~0.2
    out = evaluate(make_args(tmp_path, limit=3, models=["lexfr"]), client=ScriptedClient(client, [0, 0, 0.6]))
    summary = (out / "summary.md").read_text()
    assert float(summary_value(summary, "latency_p50_s")) < 0.1


def test_summary_reports_total_run_duration(client, tmp_path):  # noqa: F811
    out = evaluate(make_args(tmp_path, limit=2, models=["lexfr"]), client=ScriptedClient(client, [0.5, 0.5]))
    summary = (out / "summary.md").read_text()
    m = re.search(r"Total duration: ([\d.]+) s", summary)
    assert m and 1.0 <= float(m.group(1)) < 5


def test_timeout_is_recorded_and_run_continues(client, tmp_path):  # noqa: F811
    out = evaluate(make_args(tmp_path, limit=3, models=["lexfr"]), client=ScriptedClient(client, [0, "timeout", 0]))
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert "error" not in rows[0] and "error" not in rows[2]
    assert "ReadTimeout" in rows[1]["error"]
    assert summary_value((out / "summary.md").read_text(), "errors") == "1"


def test_p50_latency_ignores_failed_calls(client, tmp_path):  # noqa: F811
    # a timeout is reported under "errors", it must not drag the p50 of the answered calls
    out = evaluate(make_args(tmp_path, limit=3, models=["lexfr"]),
                   client=ScriptedClient(client, ["timeout", "timeout", 0.3]))
    summary = (out / "summary.md").read_text()
    assert float(summary_value(summary, "latency_p50_s")) >= 0.3
    assert summary_value(summary, "errors") == "2"
