"""OpenAI-compatible HTTP API.

* Open WebUI: Admin Settings → Connections → OpenAI API → URL `http://lexfr-api:8000/v1`
  (pre-configured by docker-compose). Each strategy appears as a model (lexfr, lexfr-rag-dense…).
* n8n / scripts: POST /v1/chat/completions, POST /search, GET /articles.
* Updates: POST /admin/update (header `X-Admin-Token`) — called nightly by the n8n workflow.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from datetime import datetime, timezone

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .codes import canonical_title
from .config import get_settings
from .factory import default_assistant
from .pipeline import DEFAULT_STRATEGY, STRATEGIES
from .retrieval.retriever import RetrievalOptions
from .text import normalize_article_number

log = logging.getLogger("lexfr.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="LexFR API", version=__version__)
settings = get_settings()


def check_key(authorization: str | None = Header(default=None)):
    if settings.api_key and authorization != f"Bearer {settings.api_key}":
        raise HTTPException(401, "Invalid API key")


# ---------------------------------------------------------------- schemas
class ChatRequest(BaseModel):
    model: str = DEFAULT_STRATEGY
    messages: list[dict]
    stream: bool = False
    top_k: int | None = None
    rerank: bool | None = None
    codes: list[str] | None = Field(default=None, description="restrict retrieval to these LEGITEXT ids")


class SearchRequest(BaseModel):
    query: str
    top_k: int = 6
    mode: str = "hybrid"
    rerank: bool = True
    codes: list[str] | None = None


def _source_dict(r) -> dict:
    c = r.chunk
    return {
        "citation": c.citation,
        "code": c.code_title,
        "number": c.number,
        "article_id": c.article_id,
        "url": c.url,
        "status": c.status,
        "start_date": c.start_date,
        "breadcrumb": c.breadcrumb,
        "text": c.text,
        "score": r.score,
        "retriever": r.retriever,
    }


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    info = {"status": "ok", "version": __version__, "llm": settings.llm_model, "embed": settings.embed_model}
    try:
        info["indexed_chunks"] = default_assistant().retriever.store.count()
    except Exception as e:  # qdrant not reachable yet
        info["status"] = "degraded"
        info["error"] = str(e)
    return info


@app.get("/v1/models", dependencies=[Depends(check_key)])
def list_models():
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {"id": s.id, "object": "model", "created": now, "owned_by": "lexfr", "description": s.description}
            for s in STRATEGIES.values()
        ],
    }


@app.post("/v1/chat/completions", dependencies=[Depends(check_key)])
def chat(req: ChatRequest):
    assistant = default_assistant()
    overrides = {k: v for k, v in {"top_k": req.top_k, "rerank": req.rerank, "text_ids": req.codes}.items() if v is not None}
    cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    try:
        if not req.stream:
            ans = assistant.answer(req.messages, req.model, **overrides)
            return {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ans.content}, "finish_reason": "stop"}],
                # non-standard extras, used by eval/run_eval.py
                "lexfr": {
                    "answer": ans.text,
                    "sources": [_source_dict(s) for s in ans.sources],
                    "citations": [str(c) for c in ans.citations],
                    "unverified_citations": [str(c) for c in ans.unverified],
                    "timings": ans.timings,
                },
            }
        prepared = assistant.prepare(req.messages, req.model, **overrides)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    def sse():
        def chunk(delta: dict, finish: str | None = None) -> str:
            data = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

        yield chunk({"role": "assistant", "content": ""})
        try:
            for piece in assistant.stream(prepared):
                yield chunk({"content": piece})
        except Exception as e:  # surface LLM errors in the chat instead of a broken stream
            log.exception("LLM error")
            yield chunk({"content": f"\n\n❌ Erreur du modèle : {e}"})
        yield chunk({}, "stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


@app.post("/search", dependencies=[Depends(check_key)])
def search(req: SearchRequest):
    r = default_assistant().retriever
    results = r.retrieve(req.query, RetrievalOptions(req.mode, settings.candidates_k, req.top_k, req.rerank, req.codes))
    return {"query": req.query, "results": [_source_dict(x) for x in results]}


@app.get("/articles", dependencies=[Depends(check_key)])
def articles(number: str, code: str | None = None):
    store = default_assistant().retriever.store
    title = canonical_title(code) if code else None
    chunks = store.find_by_number(normalize_article_number(number), title or code)
    return {"results": [{"citation": c.citation, "url": c.url, "status": c.status, "text": c.text} for c in chunks]}


# ---------------------------------------------------------------- admin: nightly update
_update_lock = threading.Lock()
_update_status: dict = {"running": False}


def _run_update():
    from .indexing import update_from_dila

    with _update_lock:
        _update_status.update(running=True, started=datetime.now(timezone.utc).isoformat(), error=None)
        try:
            a = default_assistant()
            stats = update_from_dila(settings, a.retriever.store, a.retriever.embedder)
            _update_status["result"] = str(stats)
        except Exception as e:
            log.exception("Update failed")
            _update_status["error"] = str(e)
        finally:
            _update_status.update(running=False, finished=datetime.now(timezone.utc).isoformat())


def check_admin(x_admin_token: str | None = Header(default=None)):
    if x_admin_token != settings.admin_token:
        raise HTTPException(403, "Invalid admin token")


@app.post("/admin/update", dependencies=[Depends(check_admin)])
def admin_update(background: BackgroundTasks):
    if _update_status.get("running"):
        return {"accepted": False, "status": _update_status}
    background.add_task(_run_update)
    return {"accepted": True}


@app.get("/admin/status", dependencies=[Depends(check_admin)])
def admin_status():
    return _update_status
