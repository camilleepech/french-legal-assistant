# Experiment log

Add one row per evaluation run. Keep the `eval/results/<timestamp>/summary.md` path so the run can be traced.

| Date | Strategy | LLM | Codes | Changes vs. previous | Recall@5 | Cit. prec. | Halluc. | Key facts | Behaviour | p50 latency | Results |
|---|---|---|---|---|---|---|---|---|---|---|---|
| | lexfr-baseline | qwen2.5:3b | — | first run | – | – | | | | | |
| | lexfr-prompt | qwen2.5:3b | — | system prompt v1 | – | – | | | | | |
| | lexfr-rag-hybrid | qwen2.5:3b | travail, civil, conso, CGI | | | | | | | | |
| | lexfr | qwen2.5:3b | " | + reranker | | | | | | | |
