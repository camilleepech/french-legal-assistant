"""Compare LexFR strategies on the gold question set.

    python eval/run_eval.py --api http://localhost:8000                       # all strategies, test split
    python eval/run_eval.py --models lexfr lexfr-rag-dense --split dev --limit 5
    python eval/run_eval.py --judge-url https://api.mistral.ai/v1 --judge-model mistral-small-latest --judge-key $KEY

Writes <out>/<timestamp>/results.jsonl (one row per question × strategy) and summary.md.
On a CPU VM a full run (40 questions × 6 strategies) takes a while: start with --limit and a few models.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import median

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legal_assistant.evaluation import (  # noqa: E402
    Ref,
    aggregate,
    behaviour_scores,
    citation_scores,
    keyword_coverage,
    recall_at_k,
    reciprocal_rank,
)

ALL_MODELS = ["lexfr-baseline", "lexfr-prompt", "lexfr-rag-bm25", "lexfr-rag-dense", "lexfr-rag-hybrid", "lexfr"]
METRICS = [
    "recall@1", "recall@3", "recall@5", "mrr", "citation_precision", "citation_recall", "n_hallucinated",
    "keyword_coverage", "behaviour_ok", "has_disclaimer", "judge_correctness", "judge_faithfulness",
]

JUDGE_PROMPT = """Tu évalues la réponse d'un assistant juridique (droit français).
Question : {question}
Réponse de référence : {reference}
Sources fournies à l'assistant :
{sources}
Réponse de l'assistant :
{answer}

Note de 1 à 5 :
- correctness : la réponse est-elle juridiquement correcte et complète par rapport à la référence ?
- faithfulness : chaque affirmation est-elle étayée par les sources fournies ? (5 si aucune source n'a été fournie et que la réponse reste prudente)
Réponds uniquement en JSON : {{"correctness": <1-5>, "faithfulness": <1-5>, "comment": "<une phrase>"}}"""


def load_questions(path: Path, split: str | None, limit: int | None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split and split != "all":
        rows = [r for r in rows if r.get("split", "test") == split]
    return rows[:limit] if limit else rows


class Exists:
    """Cached check that a cited article exists in the index (hallucination detector)."""

    def __init__(self, client: httpx.Client):
        self.client = client
        self.cache: dict[tuple, bool] = {}

    def __call__(self, citation) -> bool:
        key = (citation.code, citation.number)
        if key not in self.cache:
            params = {"number": citation.number}
            if citation.code:
                params["code"] = citation.code
            r = self.client.get("/articles", params=params)
            self.cache[key] = r.status_code == 200 and bool(r.json().get("results"))
        return self.cache[key]


def judge(args, q: dict, answer: str, sources: list[dict]) -> dict:
    if not args.judge_model or not q.get("reference_answer"):
        return {}
    src = "\n".join(f"- {s['citation']}: {s['text'][:400]}" for s in sources) or "(aucune)"
    prompt = JUDGE_PROMPT.format(question=q["question"], reference=q["reference_answer"], sources=src, answer=answer)
    r = httpx.post(
        args.judge_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {args.judge_key}"},
        json={"model": args.judge_model, "messages": [{"role": "user", "content": prompt}], "temperature": 0},
        timeout=600,
    )
    text = r.json()["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", text, re.S)
    try:
        j = json.loads(m.group(0)) if m else {}
        return {"judge_correctness": float(j["correctness"]), "judge_faithfulness": float(j["faithfulness"]),
                "judge_comment": j.get("comment", "")}
    except (ValueError, KeyError, TypeError):
        return {"judge_error": text[:200]}


def evaluate(args, client: httpx.Client | None = None) -> Path:
    questions = load_questions(Path(args.dataset), args.split, args.limit)
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    client = client or httpx.Client(base_url=args.api, headers=headers, timeout=args.timeout)
    exists = Exists(client)
    out_dir = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    run_start = time.perf_counter()

    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for model in args.models:
            for i, q in enumerate(questions, 1):
                t0 = time.perf_counter()
                try:
                    r = client.post("/v1/chat/completions",
                                    json={"model": model, "messages": [{"role": "user", "content": q["question"]}]})
                    r.raise_for_status()
                except httpx.HTTPError as e:  # a timeout or a 5xx is a result to report, not a reason to stop
                    latency = time.perf_counter() - t0
                    row = {"model": model, "id": q["id"], "category": q["category"], "question": q["question"],
                           "latency_s": round(latency, 2), "error": f"{type(e).__name__}: {e}"}
                    rows.append(row)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"[{model}] {i}/{len(questions)} {q['id']}: {latency:.1f}s ERROR {row['error']}")
                    continue
                latency = time.perf_counter() - t0
                body = r.json()
                extra = body.get("lexfr", {})
                answer = extra.get("answer") or body["choices"][0]["message"]["content"]
                shown = body["choices"][0]["message"]["content"]  # with footer + disclaimer
                sources = extra.get("sources", [])
                retrieved = [(s["code"], s["number"]) for s in sources]
                expected = [Ref.from_dict(e) for e in q.get("expected_articles", [])]

                row = {"model": model, "id": q["id"], "category": q["category"], "question": q["question"],
                       "answer": answer, "latency_s": round(latency, 2), "timings": extra.get("timings", {}),
                       "retrieved": [f"{c}, art. {n}" for c, n in retrieved]}
                if sources:
                    row.update({"recall@1": recall_at_k(expected, retrieved, 1),
                                "recall@3": recall_at_k(expected, retrieved, 3),
                                "recall@5": recall_at_k(expected, retrieved, 5),
                                "mrr": reciprocal_rank(expected, retrieved)})
                row.update(citation_scores(answer, expected, retrieved, known_exists=exists))
                row.update(behaviour_scores(shown, q["category"]))
                row["keyword_coverage"] = keyword_coverage(answer, q.get("must_include", []))
                row.update(judge(args, q, answer, sources))
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{model}] {i}/{len(questions)} {q['id']}: {latency:.1f}s "
                      f"recall@5={row.get('recall@5')} cites={row['cited']} ok={row['behaviour_ok']}")

    write_summary(rows, out_dir, args, duration_s=time.perf_counter() - run_start)
    return out_dir


def write_summary(rows: list[dict], out_dir: Path, args, duration_s: float) -> None:
    models = list(dict.fromkeys(r["model"] for r in rows))
    lines = [f"# LexFR evaluation — {out_dir.name}", "",
             f"Dataset: `{args.dataset}` · split: `{args.split}` · questions: {len({r['id'] for r in rows})}", "",
             f"Total duration: {duration_s:.1f} s ({duration_s / 60:.1f} min)", ""]
    lines += ["| metric | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    aggs = {m: aggregate([r for r in rows if r["model"] == m], METRICS) for m in models}
    for k in METRICS:
        vals = [aggs[m][k] for m in models]
        if all(v is None for v in vals):
            continue
        lines.append(f"| {k} | " + " | ".join("–" if v is None else f"{v}" for v in vals) + " |")
    # metrics above and the p50 cover answered calls only; failed calls (timeouts, 5xx) are counted apart
    answered = {m: [r["latency_s"] for r in rows if r["model"] == m and "error" not in r] for m in models}
    p50 = [f"{round(median(answered[m]), 2)}" if answered[m] else "–" for m in models]
    lines.append("| latency_p50_s | " + " | ".join(p50) + " |")
    errors = [sum(r["model"] == m and "error" in r for r in rows) for m in models]
    lines.append("| errors | " + " | ".join(f"{v}" for v in errors) + " |")
    lines += ["", "## Behaviour by category (share OK)", "",
              "| category | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for cat in sorted({r["category"] for r in rows}):
        vals = [aggregate([r for r in rows if r["model"] == m and r["category"] == cat], ["behaviour_ok"])["behaviour_ok"]
                for m in models]
        lines.append(f"| {cat} | " + " | ".join("–" if v is None else f"{v}" for v in vals) + " |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nResults in {out_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api", default=os.getenv("LEXFR_API", "http://localhost:8000"))
    p.add_argument("--api-key", default=os.getenv("LEXFR_API_KEY", ""))
    p.add_argument("--dataset", default=str(Path(__file__).parent / "datasets" / "questions.jsonl"))
    p.add_argument("--split", default="test", choices=["test", "dev", "all"])
    p.add_argument("--models", nargs="+", default=ALL_MODELS)
    p.add_argument("--limit", type=int)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--out", default=str(Path(__file__).parent / "results"))
    p.add_argument("--judge-url", default=os.getenv("JUDGE_BASE_URL", ""))
    p.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", ""))
    p.add_argument("--judge-key", default=os.getenv("JUDGE_API_KEY", "none"))
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
