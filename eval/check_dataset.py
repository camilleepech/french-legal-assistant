"""Check the gold question set against the live index.

    python eval/check_dataset.py --api http://localhost:8000 --api-key $LEXFR_API_KEY [--dataset questions.jsonl]

Fails (exit 1) when an `expected_articles` entry is not in the index. Also lists the `must_include` facts
that do not appear verbatim in the gold articles' text: those need a human look (the fact may be paraphrased,
or the reference may be wrong).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legal_assistant.evaluation import fact_in  # noqa: E402

Fetch = Callable[[str | None, str], list[str]]  # (code, number) -> texts of the matching chunks in force


@dataclass
class Report:
    missing: list[tuple[str, str]] = field(default_factory=list)  # (question id, "Code, art. N")
    unsupported: list[tuple[str, str]] = field(default_factory=list)  # (question id, fact)


def check_dataset(questions: list[dict], fetch: Fetch) -> Report:
    report = Report()
    for q in questions:
        gold = []
        for ref in q.get("expected_articles", []):
            texts = fetch(ref.get("code"), ref["number"])
            if not texts:
                report.missing.append((q["id"], f"{ref.get('code')}, art. {ref['number']}"))
            gold += texts
        corpus = " ".join(gold)
        report.unsupported += [(q["id"], fact) for fact in q.get("must_include", []) if not fact_in(fact, corpus)]
    return report


def api_fetch(client: httpx.Client) -> Fetch:
    def fetch(code: str | None, number: str) -> list[str]:
        params = {"number": number, **({"code": code} if code else {})}
        r = client.get("/articles", params=params)
        r.raise_for_status()
        return [a["text"] for a in r.json()["results"] if a.get("status", "VIGUEUR") == "VIGUEUR"]

    return fetch


DATASETS = Path(__file__).resolve().parent / "datasets"
LOCAL_HOSTS = ("localhost", "127.0.0.1", "lexfr-api")  # the API on this machine, or from another container


def resolve_dataset(name: str) -> Path:
    """Only files of eval/datasets/ can be checked: the argument is a file name, not a path."""
    candidates = {p.name: p for p in DATASETS.glob("*.jsonl")}
    if name not in candidates:
        raise ValueError(f"unknown dataset {name!r}; choose one of {sorted(candidates)}")
    return candidates[name]


def local_api_url(url: str) -> str:
    """The check only talks to a LexFR API on this machine (directly or through an SSH tunnel)."""
    parts = urlsplit(url)
    hosts = {h: h for h in LOCAL_HOSTS}
    if parts.scheme not in ("http", "https") or parts.hostname not in hosts:
        raise ValueError(f"--api must point to a local LexFR API ({', '.join(LOCAL_HOSTS)}), got {url!r}")
    scheme = "https" if parts.scheme == "https" else "http"
    return f"{scheme}://{hosts[parts.hostname]}:{int(parts.port or 8000)}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api", default=os.getenv("LEXFR_API", "http://localhost:8000"))
    p.add_argument("--api-key", default=os.getenv("LEXFR_API_KEY", ""))
    p.add_argument("--dataset", default="questions.jsonl", help="file name in eval/datasets/")
    args = p.parse_args()
    try:
        dataset, api = resolve_dataset(args.dataset), local_api_url(args.api)
    except ValueError as e:
        p.error(str(e))
    questions = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    with httpx.Client(base_url=api, headers=headers, timeout=30) as client:
        report = check_dataset(questions, api_fetch(client))
    n_refs = sum(len(q.get("expected_articles", [])) for q in questions)
    print(f"{len(questions)} questions, {n_refs} expected articles, {len(report.missing)} missing from the index")
    for qid, ref in report.missing:
        print(f"  MISSING  {qid}: {ref}")
    print(f"{len(report.unsupported)} must_include facts not found verbatim in the gold articles (check by hand)")
    for qid, fact in report.unsupported:
        print(f"  CHECK    {qid}: {fact!r}")
    return 1 if report.missing else 0


if __name__ == "__main__":
    sys.exit(main())
