# ⚖️ LexFR — Legal assistant for French legislation

A domain-specific LLM assistant that answers questions on French law (Code du travail, Code civil, Code de la
consommation, Code général des impôts… and eventually all of LEGI). It is **grounded in the official consolidated
texts** from DILA / Légifrance, **cites the exact articles** with links, and explains them for non-experts,
**without giving personalised legal advice**.

> ⚠️ Educational project. Answers are legal *information*, not legal *advice*. Always check the version in force on
> [Légifrance](https://www.legifrance.gouv.fr) and consult a professional for your own situation.

Runs fully on a **CPU-only Proxmox VM with Docker**: Ollama · Qdrant · Open WebUI · n8n · a FastAPI RAG service.

---

## Architecture

```
 Open WebUI :3000 ──OpenAI API──▶ lexfr-api :8000 ──▶ exact article lookup ─┐
   (chat, tool,                    (FastAPI)          hybrid search ────────┼─▶ Qdrant (bge-m3 dense + BM25 sparse, RRF)
    filter, pipe)                      │              rerank (ONNX, CPU) ───┘
        │                              └──▶ Ollama :11434 — qwen2.5:3b (chat) + bge-m3 (embeddings)
 n8n :5678 ── nightly ──▶ /admin/update ──▶ DILA daily LEGI archives (new versions in, old versions out)
```

Each **strategy** studied in the course is exposed as a selectable model, both in Open WebUI and for the evaluation script:

| Model id | Strategy |
|---|---|
| `lexfr-baseline` | raw LLM |
| `lexfr-prompt` | pre-prompting (guardrails), no retrieval |
| `lexfr-rag-bm25` / `lexfr-rag-dense` / `lexfr-rag-hybrid` | RAG with lexical / semantic / hybrid retrieval |
| `lexfr` | hybrid RAG + cross-encoder reranking (**default**) |
| + `LLM_MODEL=lexfr-ft` | same, with a LoRA fine-tuned generator ([finetune/](finetune/README.md)) |

Every answer ends with a **deterministic** footer (added by code, not by the LLM):
* a list of Légifrance links, with the articles actually cited marked ✅;
* a warning for any cited article that is not among the retrieved sources;
* the legal disclaimer.

## Quick start (on the VM)

```bash
git clone https://github.com/<you>/french-legal-assistant.git && cd french-legal-assistant
make env && nano .env          # set secrets + VM_HOST
make up                        # build & start everything (first start pulls ~3 GB of models)
make load-hf                   # load pre-embedded codes from LEXFR_CODES (fast on CPU)
make ask Q="Quelle est la durée maximale de la période d'essai d'un cadre ?"
```
Then open **Open WebUI** at `http://<vm>:3000`, **n8n** at `http://<vm>:5678` and the **API docs** at `http://<vm>:8000/docs`.
For the full guide (Proxmox CPU type, Open WebUI tool/filter/pipe, n8n import), see [docs/05_deployment_proxmox.md](docs/05_deployment_proxmox.md).

### Two ways to load the law
| | `make load-hf` | `make bootstrap` |
|---|---|---|
| Source | [AgentPublic/legi](https://huggingface.co/datasets/AgentPublic/legi): LEGI already chunked and **embedded with bge-m3** by DINUM | Official [DILA LEGI XML](https://echanges.dila.gouv.fr/OPENDATA/LEGI/) dump |
| CPU cost | Copies vectors, takes minutes | Embeds every article, takes hours for big codes |
| Use | Recommended start; the "all of LEGI" stretch goal | Full control over parsing and chunking; daily updates always use this path |

## Local development (without Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[api,hf,rerank,dev]"
pytest -q                      # 55 tests on LEGI XML fixtures — no Ollama/Qdrant needed
```

## Repository layout

```
├── src/legal_assistant/
│   ├── ingest/           legi_parser.py (LEGI XML → articles, streamed from .tar.gz) · chunking.py
│   │                     download.py (DILA archives) · hf_loader.py (pre-embedded parquet)
│   ├── retrieval/        embeddings.py · sparse.py (BM25 → sparse vectors) · store.py (Qdrant)
│   │                     reranker.py · retriever.py (exact lookup → hybrid → rerank)
│   ├── generation/       prompts.py (guardrails) · llm.py · citations.py (extract & verify references)
│   ├── pipeline.py       strategies + answer assembly        ├── api.py   OpenAI-compatible API
│   ├── indexing.py       build / update the index            ├── cli.py   `lexfr` command
│   └── evaluation.py     metrics
├── openwebui/            tools/french_law_search.py · functions/legal_disclaimer_filter.py · functions/n8n_pipe.py
├── n8n/workflows/        nightly LEGI update · chat webhook
├── eval/                 datasets/questions.jsonl (gold set) · check_dataset.py · run_eval.py
├── finetune/             RAFT dataset builder · QLoRA training · merge → GGUF → Ollama
├── docs/                 specification · evaluation · course plan · architecture · deployment · experiment log
├── docker-compose.yml · Dockerfile · Makefile · .env.example
└── tests/                unit + API + end-to-end eval tests (fake LLM / embedder, in-memory Qdrant)
```

## Documentation
1. [Problem specification & success criteria](docs/01_specification.md)
2. [Evaluation methodology](docs/02_evaluation.md)
3. [Course plan (5 × 3 h)](docs/03_course_plan.md)
4. [Architecture & design decisions](docs/04_architecture.md)
5. [Deployment on Proxmox](docs/05_deployment_proxmox.md)
6. [Experiment log](docs/experiments.md)

## `lexfr` CLI
`codes` · `download` · `ingest <tar|dir>` · `load-hf` · `bootstrap` · `update` · `set-state` · `search` · `ask` · `stats` ·
`check-embeddings` · `export-markdown` · `serve`. Run `lexfr <cmd> -h` for details, or `docker compose exec lexfr-api lexfr …` on the VM.

## Licence & data
Code: MIT. Legal texts: DILA open data (LEGI), and the DINUM pre-embedded dataset, both under the
[Licence Ouverte / Etalab 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/). Only Légifrance is authoritative.
