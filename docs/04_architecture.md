# 4. Architecture

```
                       ┌───────────────────────── Proxmox VM (Docker, CPU only) ─────────────────────────┐
                       │                                                                                  │
  User ──▶ Open WebUI :3000 ──(OpenAI API)──▶ lexfr-api :8000 ──▶ Qdrant :6333 (dense bge-m3 + BM25 sparse)│
                       │   │  tool / filter / pipe        │  ▲                                            │
                       │   │                              │  └── fastembed reranker (ONNX, CPU)           │
                       │   └──▶ Ollama :11434 ◀───────────┘      chat LLM (qwen2.5:3b) + embeddings (bge-m3)│
                       │                                                                                  │
                       │  n8n :5678 ── nightly ──▶ POST /admin/update ──▶ DILA daily LEGI archives         │
                       │      └── webhook /lexfr-chat ◀── Open WebUI pipe                                  │
                       └──────────────────────────────────────────────────────────────────────────────────┘
  Data sources:  DILA LEGI XML (echanges.dila.gouv.fr/OPENDATA/LEGI)  ·  DINUM pre-embedded LEGI (HF AgentPublic/legi)
```

## Request flow (`lexfr` strategy)
1. **Exact lookup:** article numbers in the question (`L1234-9`, `art. 1240 du code civil`) are fetched directly by payload filter.
2. **Hybrid search:** the dense bge-m3 vector and the BM25 sparse vector each give their top 30, fused with Reciprocal Rank Fusion inside Qdrant.
3. **Reranking:** a multilingual cross-encoder rescores the candidates, and the top 6 are kept.
4. **Generation:** the system prompt holds the guardrails; the user message holds the SOURCES (citation, date in force, place in the code plan, text) and the question.
5. **Post-processing (deterministic, not done by the LLM):** a sources list with Légifrance links (✅ = cited), a warning for any cited reference that is **not** among the sources, and the disclaimer.

## Design decisions
| Decision | Why |
|---|---|
| 1 article = 1 chunk (split above 2,500 characters) | The article is the unit people cite, so citations stay exact. A header (code, number, plan) makes each chunk self-contained |
| Hybrid dense + BM25 | Legal text mixes concepts ("licenciement abusif") and exact tokens (`L1234-9`, "préavis"). BM25 is strong on the second |
| bge-m3 | Multilingual, good French quality, 8k context, served by Ollama, and the **same model** DINUM used for its pre-embedded dataset |
| Qdrant | Named dense and sparse vectors, server-side RRF, payload filters (code, number, status), int8 quantisation for large corpora |
| Reranker with fastembed/ONNX (int8) | No PyTorch in the image; on the 4-vCPU VM ~2.6 s for 20 candidates cut to 800 characters (`RERANK_MAX_CHARS`), +0.8 GB RAM; fp32 is 2x slower and needs ~0.4 GB more |
| OpenAI-compatible API, strategies as "models" | Open WebUI, n8n and the eval script all use the same endpoint, so strategies can be swapped from the UI |
| Disclaimer and sources added in code | 100 % reliable, unlike asking a small LLM to remember to add them |
| Only `VIGUEUR` / `ABROGE_DIFF` (and optionally `VIGUEUR_DIFF`) versions | Answers must reflect the law in force; future versions are labelled |

## Keeping data up to date
* **Initial load:**
  * Either `lexfr load-hf`, which copies pre-computed vectors (fast on CPU).
  * Or `lexfr bootstrap`, which downloads the DILA snapshot and embeds it locally (slow).
* **Daily:** n8n calls `POST /admin/update`. This downloads every `LEGI_<timestamp>.tar.gz` newer than `data/state.json`:
  * new in-force versions are re-embedded and upserted;
  * `MODIFIE` and `ABROGE` versions, and the ids listed in `liste_suppression_legi.dat`, are deleted.
* After `load-hf`, run `lexfr set-state <YYYYMMDD-HHMMSS>` with the dataset date so that the daily updates continue from there.
