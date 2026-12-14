# 3. Course plan — 5 sessions × 3 h

| # | Theme | In class | Deliverable (commit / PR) |
|---|---|---|---|
| **S1** | Specification & data | Read [01_specification.md](01_specification.md) and adapt it with the "client". Deploy the stack on the VM ([05_deployment_proxmox.md](05_deployment_proxmox.md)). Explore LEGI: XML structure, article versions (`ETAT`), codes. Load 1–2 codes (`make load-hf`). | Stack running; spec validated; `lexfr search` works |
| **S2** | Baseline, pre-prompting & evaluation set | Chat with `lexfr-baseline` and `lexfr-prompt`: list the failures (invented articles, outdated rules, advice given). Verify the seed questions on Légifrance and extend them to ≥ 80. First eval run. Tune the system prompt and the Open WebUI parameters (temperature, num_ctx). | `questions.jsonl` v1; baseline vs. prompt scores |
| **S3** | RAG | Chunking choices, bge-m3 embeddings, Qdrant. Compare `lexfr-rag-bm25`, `-dense` and `-hybrid`. Compare with Open WebUI's built-in Knowledge RAG (`make export-kb`). Install the Open WebUI **tool** and **filter**. | Retrieval metrics table; chosen configuration |
| **S4** | Reranking, hybrid & orchestration | Enable the reranker (`lexfr`); sweep `CANDIDATES_K` and `TOP_K`; try `QUERY_REWRITE`. Import the n8n workflows (nightly update + chat webhook) and plug the n8n **pipe** into Open WebUI. | Reranking gain measured; n8n update running |
| **S5** | Fine-tuning (LoRA) & final demo | Build the RAFT dataset, train QLoRA on a GPU (Colab), serve the GGUF in Ollama, evaluate. Final comparison, human review, limits and next steps. | Final report and demo |

## Experiments worth trying (pick some)
* Chunking: one article per chunk vs. fixed 512 tokens vs. adding parent-section context.
* Embeddings: bge-m3 vs. `multilingual-e5` vs. a French legal model (compare Recall@5).
* Rerankers: `jinaai/jina-reranker-v2-base-multilingual` vs. `BAAI/bge-reranker-v2-m3` (both run with fastembed/ONNX: just change `RERANKER_MODEL`).
* LLMs on CPU: `qwen2.5:3b`, `llama3.2:3b`, `gemma3:4b`, `mistral:7b` (quality vs. latency).
* Restricting retrieval to a code detected in the question (`codes` parameter of the API).
* Citation verification: re-ask the LLM when unverified references are detected.
