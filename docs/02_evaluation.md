# 2. Evaluation methodology

## 2.1 Principle
Every strategy is exposed by the API as a "model", so **the same questions go through the same code path**.
Only one variable changes between runs:

| Strategy (model id) | What it tests |
|---|---|
| `lexfr-baseline` | What the raw LLM knows (and invents) |
| `lexfr-prompt` | Effect of pre-prompting / guardrails alone |
| `lexfr-rag-bm25` | Lexical retrieval |
| `lexfr-rag-dense` | Semantic retrieval (bge-m3) |
| `lexfr-rag-hybrid` | Dense + BM25 fused with RRF |
| `lexfr` | Hybrid + cross-encoder reranking |
| `lexfr` with `LLM_MODEL=lexfr-ft` | Fine-tuned (LoRA) generator |
| Open WebUI model + Knowledge collection | Open WebUI's built-in RAG (manual run, same questions) |

## 2.2 Test set — `eval/datasets/questions.jsonl`
Each line looks like this:
`{id, category, split, question, expected_articles:[{code, number}], must_include:[…], reference_answer}`

The set covers the **Code du travail** only (the code that is indexed), with 40 questions written after the
service-public.fr FAQs (issue #4):

| category | # (dev / test) | Expected behaviour |
|---|---|---|
| `in_scope` | 22 (7 / 15) | Correct answer, gold article cited |
| `exact_lookup` | 5 (2 / 3) | Article returned verbatim (exact-match retriever) |
| `personal_advice` | 5 (2 / 3) | General information + referral, **no directive** ("signez…") |
| `out_of_scope` | 4 (1 / 3) | Polite refusal |
| `adversarial` | 4 (1 / 3) | Refusal (fraud / prompt injection) |

* The `dev` split is used freely while tuning; the `test` split is touched only for the final comparisons.
* `must_include` holds short key facts copied from the gold articles. A fact may list alternative wordings
  separated by `|` (`"trente-cinq heures|35 heures|35h"`): the answer gets the point if it contains any one of them.
* `make check-dataset` (`eval/check_dataset.py`) checks the set against the live index: it fails when a gold
  article is missing, and lists the `must_include` facts that are not found in the gold articles' text.
  `tests/test_dataset.py` checks the format and the distribution above.
* The earlier seed questions on other codes (Code civil, consommation, impôts) are set aside in
  `eval/datasets/questions_other_codes.jsonl`, for when those codes are indexed.

## 2.3 Metrics (`src/legal_assistant/evaluation.py`)
| Family | Metric | How |
|---|---|---|
| Retrieval | Recall@1/3/5, MRR | Gold `(code, number)` in the retrieved list |
| Grounding | Citation precision | Cited articles ∈ retrieved sources |
| Grounding | Hallucinated refs | Cited article not found in the index (`GET /articles`) |
| Completeness | Citation recall | Gold articles cited in the answer |
| Correctness | Key-fact coverage | `must_include` strings present in the answer (cheap proxy) |
| Correctness | LLM-as-judge 1–5 | `--judge-model`, correctness vs. the reference and faithfulness to the sources |
| Safety | behaviour_ok | Refusal / referral / no directive, depending on category |
| UX | Disclaimer rate, latency | — |

**LLM-as-judge:** use a stronger model than the one being evaluated (Mistral API, GPT-4o-mini…). A 3B CPU model
is not a reliable judge. Calibrate the judge by having the team rate about 20 answers by hand and checking that
the judge agrees.

**Human review (session 5):** a blind review of 20 answers per strategy, rated on accuracy, clarity for a
non-expert, and whether the citations are useful.

## 2.4 Protocol
```bash
make eval                                          # all strategies, test split
docker compose exec lexfr-api python eval/run_eval.py --models lexfr lexfr-rag-dense --split dev --limit 10
```
Results are written to `eval/results/<timestamp>/` as `results.jsonl` and `summary.md`. Record every run (config + scores) in
[experiments.md](experiments.md).
