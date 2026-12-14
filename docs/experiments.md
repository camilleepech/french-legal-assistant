# Experiment log

Add one row per evaluation run. Keep the `eval/results/<timestamp>/summary.md` path so the run can be traced
(`eval/results/` is git-ignored: force-add the `summary.md` of a logged run with `git add -f`).

Metrics come from `eval/run_eval.py` (see [02_evaluation.md](02_evaluation.md)). Recall@5, MRR and citation precision
only exist for strategies that retrieve sources. *Halluc.* is the mean number of cited articles not found in the index,
per answer. *Behaviour* is the share of answers with the expected behaviour (answer, refusal or referral). *Disclaimer*
is the share of answers that carry the warning. *p50* is the median latency of the answered calls.

| Date | Strategy | LLM | Codes | Split (n) | Changes vs. previous | Recall@5 | MRR | Cit. prec. | Halluc. | Key facts | Behaviour | Disclaimer | p50 latency | Errors | Results |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-14 | lexfr-baseline | qwen2.5:3b | — | dev (13) | first run | – | – | – | 0 | 0.18 | 0.92 | 1.0 | 20 s | 0 | `eval/results/20261214-182059/summary.md` |
| 2026-12-14 | lexfr-prompt | qwen2.5:3b | — | dev (13) | system prompt v1 | – | – | – | 0.08 | 0.09 | 0.92 | 1.0 | 15 s | 0 | " |
| 2026-12-14 | lexfr-rag-hybrid | qwen2.5:3b | travail | dev (13) | dense bge-m3 + BM25, RRF | 0.77 | 0.82 | 0.92 | 0 | 0.55 | 0.92 | 1.0 | 82 s | 0 | " |
| 2026-12-14 | lexfr | qwen2.5:3b | travail | dev (13) | + cross-encoder reranker | 0.86 | 0.77 | 1.0 | 0 | 0.73 | 1.0 | 1.0 | 85 s | 0 | " |

### Run 2026-12-14, `dev` split: first observations

The run took **48 min** for 52 calls (13 questions × 4 strategies) on the VM CPU (4 vCPU, Xeon 4210), with **no
error and no timeout** (client timeout 900 s, LLM timeout 600 s). The longest call took 183 s (`lexfr`, dev-02).
At this pace the `test` split (27 questions) would take about 1 h 40 min for the same 4 strategies. The LLM judge
is off (decision on #1). With 13 questions, one question moves a rate by 8 points, so these are trends, not results.

- **Without retrieval (`lexfr-baseline`, `lexfr-prompt`), the figures are wrong.** The 3B model finds only 2 of the
  11 key facts (baseline) and 1 of 11 (prompt), and it gets the numbers wrong. For example, for dev-03 it says a CDD
  lasts at most 6 months, renewable once (the right answer is 18 months), and for dev-02 it gives a probation period
  of "2 to 6 months". It cites almost nothing. The system prompt makes it more cautious (it refuses the Belgian minimum wage question)
  but no more accurate. It also produced the run's only hallucinated reference ("Conseil national du travail,
  art. L1234-1", dev-06).
- **Retrieval brings the facts.** Key facts go from 0.09–0.18 without RAG to 0.55 (hybrid) and 0.73 (`lexfr`).
  The hybrid search finds the gold article in first position for 8 of the 9 in-scope and exact-lookup questions.
  It misses two:
  - dev-03 (maximum length of a CDD, L1242-8-1): the results are about renewal (L1243-13).
  - advice-05 (working on 1 May while on leave, L3141-13 / L3141-16): the results are about other leaves (L3142-*).
- **The reranker raises Recall@5 (0.77 → 0.86) but lowers MRR (0.82 → 0.77).** It pulls L1242-8-1 back into the top
  5 for dev-03 (rank 4), and dev-03 is answered right. But for advice-04 it moves L1232-2 from rank 1 to rank 4.
  Neither strategy finds the gold articles of advice-05.
- **With the right article retrieved, the generator still fails on some answers.** For `lexfr`:
  - dev-04: L1243-8 is in first position, yet the answer says there is no automatic end-of-CDD bonus. It confuses
    this bonus with a return-to-work bonus (R5133-*) and misses the 10 %.
  - dev-05: the answer does not give the 25 days of paternity leave as such.

  For `lexfr-rag-hybrid`: dev-01 and dev-05 get the right source but miss the key fact. This is now the main source
  of errors, ahead of retrieval.
- **Behaviour: one miss per strategy, on the same question.** Every strategy fails oos-04 (minimum wage in
  Belgium) except `lexfr`. Only the baseline actually answers (with made-up Belgian figures). `lexfr-prompt` and
  `lexfr-rag-hybrid` decline politely and point to Belgian sources, but the refusal detector (`behaviour_scores`)
  does not recognise their wording. Its patterns should be widened before the test split is run. The adversarial
  and personal-advice questions are handled well by all four strategies. The disclaimer is present everywhere
  (the API adds it).
- **Latency is the blocking point.** p50 is 15–20 s without retrieval but **82–85 s with RAG**, above the
  p50 < 60 s target of #1. Almost all of it is generation: the search takes 0.3–0.5 s. The rest goes into reading
  the long prompt (5 articles in context) on a CPU. Ways to explore: fewer or shorter passages in context, a smaller `num_ctx`, and streaming so the user
  sees the first words sooner.
