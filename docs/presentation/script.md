# LexFR – presentation script

Talk of about 10 minutes for the EPF S9 module "GenAI – Applied Large Language Models", given by Thomas Hinton. Slides: [lexfr.pptx](lexfr.pptx) (the same text is in the speaker notes).

Every figure comes from ticket #15, `docs/experiments.md`, `eval/results/20261214-182059/summary.md` or `docs/05_deployment_proxmox.md`. Evaluation scores are from the `dev` split only (13 questions, one run, 14/12/2026); there is no score on `test`.

Before the talk: insert the demo video on slide 8 (Insert → Video), in place of the placeholder.

## Timing

| # | Slide | Duration | Clock |
|---|---|---|---|
| 1 | Title: LexFR | 0:15 | 0:00 → 0:15 |
| 2 | A general LLM gets the numbers wrong | 0:45 | 0:15 → 1:00 |
| 3 | Every challenge of the brief has an answer | 0:45 | 1:00 → 1:45 |
| 4 | 11,572 in-force articles, one chunk each | 0:45 | 1:45 → 2:30 |
| 5 | One API, every strategy exposed as a model | 1:00 | 2:30 → 3:30 |
| 6 | Exact lookup, hybrid search, then reranking | 1:00 | 3:30 → 4:30 |
| 7 | Trust the code, not the 3B model | 1:00 | 4:30 → 5:30 |
| 8 | Demo: two questions to lexfr | 2:30 | 5:30 → 8:00 |
| 9 | RAG brings the facts, the CPU brings the wait | 1:00 | 8:00 → 9:00 |
| 10 | Next: blind review and the test split | 1:00 | 9:00 → 10:00 |
| 11 | Questions? | Q&A | 10:00 → |

Total: 10:00.

## Slide 1 · Title: LexFR (0:15)

Hello, I'm Thomas Hinton. This is LexFR, an information assistant for French labour law, built for the GenAI – Applied Large Language Models module.

It answers questions on the Code du travail from the official DILA data, cites the articles it relies on, and runs entirely on a CPU-only school VM. In ten minutes: the problem, the design choices and why we made them, a demo, the first measured results, and what comes next.

## Slide 2 · A general LLM gets the numbers wrong (0:45)

French law is public, through Légifrance and the DILA open data, but it is hard to read for a non-lawyer: more than 70 codes, renumbered articles, cross-references everywhere.

A general-purpose LLM makes this worse. It invents article numbers, cites outdated versions and drifts into personal advice.

A real example: "What is the maximum probation period for a manager?" The LLM alone, and the same LLM with a careful system prompt, both answer six months, with no source. That is wrong: it is four months, article L1221-19. LexFR answers four months and cites L1221-19, with the Légifrance link.

Our evaluation run shows the same pattern. On question dev-03, the bare model says a fixed-term contract lasts at most six months. The law says eighteen months, article L1242-8-1.

## Slide 3 · Every challenge of the brief has an answer (0:45)

The course brief lists four challenges. Each one maps to a concrete choice.

Accuracy: answers come only from the retrieved articles, and the code checks every citation. Up to date: we index in-force versions only; the nightly DILA update is designed but not built yet. Complex queries: exact lookup by article number, then hybrid search and a reranker. Clarity without legal advice: a plain-language prompt, a disclaimer added by code, and a referral to a professional for personal cases.

These became requirements F1 to F8 in the spec, with the targets on the right: Recall@5 of at least 0.85, citation precision of at least 0.95, zero hallucinated references, key-fact coverage of at least 0.75, search under 3 seconds and a median full answer under 60 seconds. We will check them on the results slide.

## Slide 4 · 11,572 in-force articles, one chunk each (0:45)

The data is the LEGI database from DILA, under the Licence Ouverte, Etalab 2.0.

The key shortcut: DINUM publishes it on Hugging Face as AgentPublic/legi, already embedded with bge-m3. So the whole labour code loads in 1 minute 20, instead of hours of embedding on a CPU. We checked that our local bge-m3 gives the same vectors as the published ones: cosine similarity 0.9999.

One article is one chunk, with a header giving the code, the number and the position in the plan. The article is the unit we cite. We keep only the versions in force: 11,572 articles. Phase 2 would add the consumer code; case law and collective agreements are out of scope.

## Slide 5 · One API, every strategy exposed as a model (1:00)

Here is the architecture. The user opens Open WebUI in a browser, on the school network or through an SSH tunnel. Open WebUI talks to our FastAPI service through the OpenAI-compatible API.

Inside the API, a question goes through five steps. One: exact lookup, so "article L1234-9" returns that article directly. Two: hybrid search in Qdrant, dense bge-m3 plus BM25, fused with reciprocal rank fusion, giving 20 candidates. Three: a multilingual cross-encoder reranker, jina-reranker-v2 in int8 ONNX, keeps 6 articles. Four: qwen2.5:3b in Ollama, on CPU, generates with the instruction "cite only the sources". Five: the code, not the model, appends the footer.

A key design choice: each strategy is a "model" in Open WebUI. Baseline, prompt, the RAG variants and the final lexfr all go through the same interface and the same code, so the course methods are compared fairly. n8n is there for the nightly update, which is planned in ticket 10.

## Slide 6 · Exact lookup, hybrid search, then reranking (1:00)

Three retrieval choices.

First, exact lookup: if the question contains an article number, we fetch it directly, before any search.

Second, hybrid search. Legal questions mix concepts, like "unfair dismissal", which embeddings handle well, and exact tokens, like "L1234-9", which BM25 handles well. We fuse both.

Third, the reranker. In fp32, on full articles, it took 11 to 20 seconds per question and used so much memory that Ollama was killed. The int8 version, on the first 800 characters, takes 2.7 seconds median, uses about 0.8 GB instead of 1.7, and keeps the same top article on 8 questions out of 8. The full search is 2.7 seconds median, under the 3-second target.

Its measured effect on the dev split: Recall@5 goes from 0.77 to 0.86, but MRR drops from 0.82 to 0.77. It brings back the right article for dev-03, but pushes another one from rank 1 to rank 4 on advice-04.

## Slide 7 · Trust the code, not the 3B model (1:00)

A 3-billion-parameter model cannot be taken at its word, so the code does what must be reliable.

The footer is deterministic: sources, Légifrance links with a check mark on cited articles, and the disclaimer. A citation missing from the sources triggers a warning: our guard against invented articles.

The LLM is 100% local. The spec planned gemma4:26b on the school GPU server, but it returned 504 errors on every generation. qwen2.5:3b on CPU means less quality but more reliability, and one variable, LLM_BASE_URL, switches back.

We dropped LoRA fine-tuning: no GPU, and a fine-tuned model cites no verifiable source while the law keeps changing. We dropped the LLM judge too: a 3B model is not a reliable judge; a blind manual review replaces it.

Method: one ticket, one branch, one PR; 44 unit tests in CI without LLM or Qdrant; a coding agent, always checked on the VM. One debugging story: the school network blocks WebSockets, so Open WebUI generated answers without showing them. We switched it to HTTP long-polling.

## Slide 8 · Demo: two questions to lexfr (2:30)

Now the demo. The video shows two questions asked to the lexfr model in Open WebUI. The wait before the first word, about one minute on this CPU, is sped up in the editing.

Question one: "What is the maximum probation period for a manager?" Look at three things. The answer: four months, citing Code du travail, article L1221-19. The sources list under the answer, with a check mark on the cited article and clickable Légifrance links. And the legal disclaimer at the bottom. Remember: the LLM alone says six months.

Question two: "What does article L1234-9 of the Code du travail say?" This shows the exact lookup, requirement F2. The article is found by its number, not by similarity, and restated: severance pay is due after 8 months of continuous service.

[Play the video, about 2 minutes 30.]

## Slide 9 · RAG brings the facts, the CPU brings the wait (1:00)

The numbers come from the first evaluation run, on the dev split: 13 questions, 4 strategies, 52 calls on the VM, 48 minutes, no error.

Without retrieval, the 3B model gets the figures wrong: key-fact coverage is 0.18 for the baseline and 0.09 with the system prompt. The prompt makes the model more cautious, but not more accurate, and it produced the only hallucinated reference of the run. Retrieval brings the facts: 0.55 with hybrid search, 0.73 with the reranker, just under the 0.75 target. Recall@5 reaches 0.86, above target, and lexfr cites no invented article.

The cost is time. The median full answer is 82 to 85 seconds with RAG, against a 60-second target. The search itself takes less than half a second: the time goes into the LLM reading about 2,300 prompt tokens at 35 tokens per second on four CPU cores.

And the limit: 13 questions and one run. One question moves a rate by 8 points, so these are trends, not final results. We have no score on the test split yet.

## Slide 10 · Next: blind review and the test split (1:00)

Tickets 4 and 5 are done: the 40-question set and this first run. Next, in order: ticket 6, a blind manual review of about 15 answers, to replace the LLM judge. Ticket 7, tuning on dev, then the final measurement on the test split, about 1 hour 40 of run time. Then the consumer code, an agentic search tool in Open WebUI, and the nightly update with n8n, which must handle a gap in the DILA archives.

Other levers: for latency, send fewer or shorter sources to the model, or use a GPU. For quality, a bigger model: generation is now the main source of errors. On dev-04, lexfr has the right article first and still misses the 10% end-of-contract bonus. The refusal detector of the evaluation also misses polite refusals. And note that the reranker is licensed CC-BY-NC: fine for school, not for commercial use.

To conclude: retrieval and a footer checked by code make a small model cite correctly. On a CPU, reading speed is now the limit.

## Slide 11 · Questions? (Q&A)

Thank you. I'm happy to take questions.
