# 5. Deployment on the Proxmox VM

## 5.1 VM sizing
| Resource | Minimum | Comfortable |
|---|---|---|
| vCPU | 4 | 8+ |
| RAM | 12 GB | 16–24 GB |
| Disk | 40 GB | 100 GB+ (DILA dumps, full HF dataset: much more) |

**Important: set the CPU type to `host`.** In Proxmox, go to VM → Hardware → Processors → Type: `host`, then restart the VM.
The default type (`kvm64` / `x86-64-v2-AES`) hides AVX2/AVX-512 from the VM, and that makes Ollama several
times slower. Check from inside the VM: `grep -o -m1 'avx2' /proc/cpuinfo`.

## 5.2 Install
```bash
# Docker (Debian/Ubuntu)
curl -fsSL https://get.docker.com | sh && sudo usermod -aG docker $USER && newgrp docker

git clone https://github.com/<you>/french-legal-assistant.git && cd french-legal-assistant
make env            # creates .env — set LEXFR_ADMIN_TOKEN, WEBUI_SECRET_KEY, VM_HOST=<vm-ip>
make up             # builds lexfr-api, starts ollama, qdrant, open-webui, n8n
docker compose logs -f ollama-pull     # wait for qwen2.5:3b + bge-m3 (~3 GB)
```
Behind a school proxy, add `HTTP_PROXY`/`HTTPS_PROXY` to the Docker daemon (`/etc/systemd/system/docker.service.d/proxy.conf`)
and to `.env`.

## 5.3 Load the law
```bash
make ingest-sample     # 10-second smoke test on the fixtures
make load-hf           # FAST: pre-embedded codes from LEXFR_CODES (DINUM / AgentPublic dataset)
docker compose exec lexfr-api lexfr check-embeddings   # Ollama bge-m3 vs published vectors: expect > 0.95
docker compose exec lexfr-api lexfr set-state 20261201-000000   # dataset date → enables daily updates
make ask Q="Quel est le délai de rétractation pour un achat en ligne ?"
```
Alternative (official XML, embeds on CPU, which takes hours for big codes): `make bootstrap`.

## 5.4 Open WebUI (http://VM:3000)
1. Create the admin account (the first user becomes admin).
2. The models `lexfr`, `lexfr-rag-*` and `lexfr-prompt` come from the LexFR connection; the `qwen2.5:3b` model comes from Ollama.
   If they are missing, go to Admin Panel → Settings → Connections → OpenAI → `http://lexfr-api:8000/v1`, key = `LEXFR_API_KEY`.
3. **Tool:** Workspace → Tools → + → paste `openwebui/tools/french_law_search.py`.
4. **Filter:** Admin Panel → Functions → + → `openwebui/functions/legal_disclaimer_filter.py`.
5. **"Agentic" variant:** Workspace → Models → + → base `qwen2.5:3b`, attach the tool and the filter. In Advanced params, set temperature 0.1 and `num_ctx` 8192.
6. **n8n pipe:** Functions → + → `openwebui/functions/n8n_pipe.py`. This needs the n8n chat workflow to be active.
7. **Built-in RAG comparison:**
   * Run `make export-kb`, then copy `data/processed/markdown/*.md` into Workspace → Knowledge.
   * Attach the Knowledge collection to a model.
   * Try the options under Admin → Documents: hybrid search, a reranking model, chunk size, top k.
   * The env vars in docker-compose only apply on the first start. After that, the Admin UI wins.

## 5.5 n8n (http://VM:5678)
```bash
make n8n-import       # imports n8n/workflows/*.json
```
Open each workflow and click **Active**:
* *LexFR – nightly LEGI update*: runs at 05:30, calls `/admin/update`, then checks `/admin/status`.
* *LexFR – chat webhook*: `POST http://VM:5678/webhook/lexfr-chat` with `{"chatInput": "..."}`.

## 5.6 Troubleshooting
| Symptom | Fix |
|---|---|
| Very slow generation | CPU type `host`; use a smaller model; lower `LLM_MAX_TOKENS`; check `docker stats` |
| `lexfr` models missing in Open WebUI | `curl localhost:8000/v1/models`; check the connection URL and key |
| Answers ignore the sources / cut off | Context too small → `OLLAMA_CONTEXT_LENGTH=8192`, lower `TOP_K` |
| First request very slow | Reranker download (~1 GB) on first use. It is cached in the `models` volume |
| `RuntimeError: No update state yet` | Run `lexfr set-state …` or `lexfr bootstrap` once |
| OOM on large loads | Load codes one by one (`load-hf --folders …`); add RAM; Qdrant uses int8 quantisation |
