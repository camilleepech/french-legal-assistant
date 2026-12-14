"""Build a supervised fine-tuning (SFT) dataset from the indexed articles — RAFT style.

For each sampled article, a *teacher* LLM writes 1–2 realistic questions and a model answer that cites
the article. Each training example then contains the RAG system prompt, SOURCES made of the gold article
+ retrieved distractors (so the student learns to pick the right source and ignore the others), the
question, and the cited answer.

    # inside the lexfr-api container (needs the index) — use a strong teacher, CPU Ollama is very slow
    python finetune/build_sft_dataset.py --n-articles 400 --out data/processed/sft \\
        --teacher-url https://api.mistral.ai/v1 --teacher-model mistral-small-latest --teacher-key $KEY

Articles used in the eval *test* split are excluded to avoid leakage.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legal_assistant.factory import build_assistant  # noqa: E402
from legal_assistant.generation.prompts import SYSTEM_PROMPT_RAG, rag_user_message  # noqa: E402
from legal_assistant.models import RetrievedChunk  # noqa: E402
from legal_assistant.retrieval.retriever import RetrievalOptions  # noqa: E402

TEACHER_PROMPT = """Voici un article de loi français.

[{citation}]
{text}

Rédige {n} question(s) qu'un citoyen ou un étudiant pourrait poser et dont la réponse se trouve dans cet article,
puis une réponse claire et exacte pour chacune : réponse courte d'abord, explication simple ensuite, et citation
au format exact [{citation}]. N'ajoute aucune information absente de l'article.
Réponds uniquement en JSON : [{{"question": "...", "answer": "..."}}]"""


def test_split_numbers(dataset: Path) -> set[str]:
    nums = set()
    for line in dataset.read_text(encoding="utf-8").splitlines():
        if line.strip():
            q = json.loads(line)
            if q.get("split", "test") == "test":
                nums |= {e["number"] for e in q.get("expected_articles", [])}
    return nums


def teacher_call(client, model: str, prompt: str) -> list[dict]:
    resp = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], temperature=0.7)
    text = resp.choices[0].message.content or ""
    m = re.search(r"\[.*\]", text, re.S)
    try:
        items = json.loads(m.group(0)) if m else []
        return [x for x in items if isinstance(x, dict) and x.get("question") and x.get("answer")]
    except json.JSONDecodeError:
        return []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-articles", type=int, default=300)
    p.add_argument("--questions-per-article", type=int, default=2)
    p.add_argument("--distractors", type=int, default=3)
    p.add_argument("--out", default="data/processed/sft")
    p.add_argument("--eval-dataset", default="eval/datasets/questions.jsonl")
    p.add_argument("--teacher-url", required=True)
    p.add_argument("--teacher-model", required=True)
    p.add_argument("--teacher-key", default="none")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    from openai import OpenAI

    random.seed(args.seed)
    teacher = OpenAI(base_url=args.teacher_url, api_key=args.teacher_key, timeout=600)
    assistant = build_assistant()
    store, retriever = assistant.retriever.store, assistant.retriever
    banned = test_split_numbers(Path(args.eval_dataset))

    chunks = [c for c in store.iter_all() if c.chunk_index == 0 and c.number not in banned and len(c.text) > 80]
    random.shuffle(chunks)
    examples = []
    for i, c in enumerate(chunks[: args.n_articles], 1):
        pairs = teacher_call(teacher, args.teacher_model,
                             TEACHER_PROMPT.format(citation=c.citation, text=c.text[:3000], n=args.questions_per_article))
        for pair in pairs:
            distract = [r for r in retriever.retrieve(pair["question"], RetrievalOptions(top_k=args.distractors + 1, rerank=False))
                        if r.chunk.article_id != c.article_id][: args.distractors]
            sources = [RetrievedChunk(c, 1.0)] + distract
            random.shuffle(sources)  # the gold source is not always first
            examples.append({"messages": [
                {"role": "system", "content": SYSTEM_PROMPT_RAG},
                {"role": "user", "content": rag_user_message(pair["question"], sources)},
                {"role": "assistant", "content": pair["answer"]},
            ], "meta": {"article_id": c.article_id, "citation": c.citation}})
        print(f"{i}/{min(len(chunks), args.n_articles)} {c.citation}: {len(pairs)} pair(s)")

    random.shuffle(examples)
    n_val = max(1, int(len(examples) * args.val_ratio))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("val", examples[:n_val]), ("train", examples[n_val:])]:
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(examples) - n_val} train / {n_val} val examples to {out}")


if __name__ == "__main__":
    main()
