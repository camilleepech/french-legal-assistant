"""Check the gold question set against the live index.

    python eval/check_dataset.py --api http://localhost:8000 --api-key $LEXFR_API_KEY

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

import httpx
from unidecode import unidecode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legal_assistant.evaluation import fact_in  # noqa: E402

Fetch = Callable[[str | None, str], list[str]]  # (code, number) -> texts of the matching chunks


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
        corpus = " ".join(unidecode(" ".join(gold)).lower().split())
        report.unsupported += [(q["id"], fact) for fact in q.get("must_include", []) if not fact_in(fact, corpus)]
    return report


def api_fetch(client: httpx.Client) -> Fetch:
    def fetch(code: str | None, number: str) -> list[str]:
        params = {"number": number, **({"code": code} if code else {})}
        r = client.get("/articles", params=params)
        r.raise_for_status()
        return [a["text"] for a in r.json()["results"]]

    return fetch


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api", default=os.getenv("LEXFR_API", "http://localhost:8000"))
    p.add_argument("--api-key", default=os.getenv("LEXFR_API_KEY", ""))
    p.add_argument("--dataset", default=str(Path(__file__).parent / "datasets" / "questions.jsonl"))
    args = p.parse_args()
    questions = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    with httpx.Client(base_url=args.api, headers=headers, timeout=30) as client:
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
