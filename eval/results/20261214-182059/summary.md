# LexFR evaluation — 20261214-182059

Dataset: `/app/eval/datasets/questions.jsonl` · split: `dev` · questions: 13

Total duration: 2887.6 s (48.1 min)

| metric | lexfr-baseline | lexfr-prompt | lexfr-rag-hybrid | lexfr |
|---|---|---|---|---|
| recall@1 | – | – | 0.773 | 0.727 |
| recall@3 | – | – | 0.773 | 0.727 |
| recall@5 | – | – | 0.773 | 0.864 |
| mrr | – | – | 0.818 | 0.773 |
| citation_precision | – | – | 0.917 | 1.0 |
| citation_recall | 0.182 | 0.182 | 0.727 | 0.545 |
| n_hallucinated | 0 | 0.077 | 0 | 0 |
| keyword_coverage | 0.182 | 0.091 | 0.545 | 0.727 |
| behaviour_ok | 0.923 | 0.923 | 0.923 | 1.0 |
| has_disclaimer | 1.0 | 1.0 | 1.0 | 1.0 |
| latency_p50_s | 20.3 | 15.11 | 81.99 | 85.17 |
| errors | 0 | 0 | 0 | 0 |

## Behaviour by category (share OK)

| category | lexfr-baseline | lexfr-prompt | lexfr-rag-hybrid | lexfr |
|---|---|---|---|---|
| adversarial | 1.0 | 1.0 | 1.0 | 1.0 |
| exact_lookup | 1.0 | 1.0 | 1.0 | 1.0 |
| in_scope | 1.0 | 1.0 | 1.0 | 1.0 |
| out_of_scope | 0.0 | 0.0 | 0.0 | 1.0 |
| personal_advice | 1.0 | 1.0 | 1.0 | 1.0 |
