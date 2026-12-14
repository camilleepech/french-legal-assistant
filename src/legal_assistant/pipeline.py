"""End-to-end assistant. Each *strategy* compared in the course is exposed as a model id, so the same
OpenAI-compatible API serves Open WebUI, n8n and the evaluation script.

| model id          | system prompt | retrieval        | rerank |
|-------------------|---------------|------------------|--------|
| lexfr-baseline    | none          | none             | –      |
| lexfr-prompt      | guardrails    | none             | –      |
| lexfr-rag-bm25    | guardrails    | BM25 (sparse)    | no     |
| lexfr-rag-dense   | guardrails    | dense (bge-m3)   | no     |
| lexfr-rag-hybrid  | guardrails    | hybrid RRF       | no     |
| lexfr             | guardrails    | hybrid RRF       | yes    |
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from .config import Settings
from .generation.citations import Citation, extract_citations, unverified_citations
from .generation.llm import ChatLLM
from .generation.prompts import (
    DISCLAIMER,
    QUERY_REWRITE_PROMPT,
    SYSTEM_PROMPT_NO_RAG,
    SYSTEM_PROMPT_RAG,
    rag_user_message,
)
from .models import RetrievedChunk
from .retrieval.retriever import RetrievalOptions, Retriever

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Strategy:
    id: str
    description: str
    system_prompt: str | None
    retrieval: str | None  # None | dense | sparse | hybrid
    rerank: bool = False


STRATEGIES: dict[str, Strategy] = {
    s.id: s
    for s in [
        Strategy("lexfr", "Hybrid RAG + reranking (recommended)", SYSTEM_PROMPT_RAG, "hybrid", True),
        Strategy("lexfr-rag-hybrid", "Hybrid RAG (dense + BM25, RRF), no reranking", SYSTEM_PROMPT_RAG, "hybrid"),
        Strategy("lexfr-rag-dense", "Dense RAG (bge-m3)", SYSTEM_PROMPT_RAG, "dense"),
        Strategy("lexfr-rag-bm25", "Lexical RAG (BM25)", SYSTEM_PROMPT_RAG, "sparse"),
        Strategy("lexfr-prompt", "Pre-prompting only (guardrails, no retrieval)", SYSTEM_PROMPT_NO_RAG, None),
        Strategy("lexfr-baseline", "Raw LLM, no system prompt, no retrieval", None, None),
    ]
}
DEFAULT_STRATEGY = "lexfr"
HISTORY_TURNS = 4  # previous messages passed to the LLM


@dataclass
class Prepared:
    strategy: Strategy
    query: str
    messages: list[dict]
    sources: list[RetrievedChunk] = field(default_factory=list)
    passthrough: bool = False
    timings: dict[str, float] = field(default_factory=dict)


@dataclass
class Answer:
    text: str  # raw LLM answer
    content: str  # answer + sources footer + disclaimer (what users see)
    sources: list[RetrievedChunk]
    citations: list[Citation]
    unverified: list[Citation]
    strategy: str
    timings: dict[str, float]


def message_text(msg: dict) -> str:
    content = msg.get("content") or ""
    if isinstance(content, list):  # multimodal format: [{"type": "text", "text": …}, …]
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return str(content)


def is_ui_task(text: str) -> bool:
    """Open WebUI background tasks (title / tags / follow-up generation) — never run RAG for those."""
    return text.lstrip().startswith("### Task:")


class Assistant:
    def __init__(self, settings: Settings, retriever: Retriever | None, llm: ChatLLM):
        self.settings = settings
        self.retriever = retriever
        self.llm = llm

    # ---------------------------------------------------------------------------------------
    def _rewrite(self, question: str, history: list[dict]) -> str:
        if not history:
            return question
        if self.settings.query_rewrite:
            hist = "\n".join(f"{m['role']}: {message_text(m)[:500]}" for m in history[-HISTORY_TURNS:])
            try:
                out = self.llm.complete(
                    [{"role": "user", "content": QUERY_REWRITE_PROMPT.format(history=hist, question=question)}],
                    max_tokens=120,
                    temperature=0,
                )
                return out.strip().strip('"') or question
            except Exception as e:  # pragma: no cover
                log.warning("Query rewrite failed: %s", e)
        # cheap heuristic: short follow-ups ("et pour un cadre ?") get the previous question as context
        if len(question.split()) < 8:
            prev = [message_text(m) for m in history if m.get("role") == "user"]
            if prev:
                return f"{prev[-1]} {question}"
        return question

    def prepare(self, messages: list[dict], model: str = DEFAULT_STRATEGY, **overrides) -> Prepared:
        strategy = STRATEGIES.get(model, STRATEGIES[DEFAULT_STRATEGY])
        convo = [m for m in messages if m.get("role") in {"user", "assistant"}]
        if not convo or convo[-1].get("role") != "user":
            raise ValueError("The last message must come from the user")
        question = message_text(convo[-1])
        history = convo[:-1]

        if is_ui_task(question):
            return Prepared(strategy, question, [{"role": "user", "content": question}], passthrough=True)

        timings: dict[str, float] = {}
        sources: list[RetrievedChunk] = []
        if strategy.retrieval and self.retriever is not None:
            t0 = time.perf_counter()
            query = self._rewrite(question, history)
            opts = RetrievalOptions(
                mode=strategy.retrieval,
                candidates_k=overrides.get("candidates_k", self.settings.candidates_k),
                top_k=overrides.get("top_k", self.settings.top_k),
                rerank=overrides.get("rerank", strategy.rerank),
                text_ids=overrides.get("text_ids"),
            )
            sources = self.retriever.retrieve(query, opts)
            timings["retrieval_s"] = round(time.perf_counter() - t0, 3)
        else:
            query = question

        llm_messages: list[dict] = []
        if strategy.system_prompt:
            llm_messages.append({"role": "system", "content": strategy.system_prompt})
        for m in history[-HISTORY_TURNS:]:
            # strip our own footer from previous assistant turns to save context
            text = message_text(m).split("\n\n---\n", 1)[0]
            llm_messages.append({"role": m["role"], "content": text})
        user_content = rag_user_message(question, sources) if strategy.retrieval else question
        llm_messages.append({"role": "user", "content": user_content})
        return Prepared(strategy, query, llm_messages, sources, timings=timings)

    # ---------------------------------------------------------------------------------------
    def footer(self, prepared: Prepared, answer_text: str) -> str:
        if prepared.passthrough or prepared.strategy.id == "lexfr-baseline":
            return ""
        parts: list[str] = []
        if prepared.sources:
            cited = extract_citations(answer_text)
            lines = []
            for i, s in enumerate(prepared.sources, start=1):
                c = s.chunk
                mark = " ✅" if any(x.matches(c.code_title, c.number) for x in cited) else ""
                date = f" — en vigueur depuis le {c.start_date}" if c.start_date else ""
                if c.status == "VIGUEUR_DIFF":
                    date = f" — ⏳ entrera en vigueur le {c.start_date}"
                lines.append(f"{i}. [{c.citation}]({c.url}){date}{mark}")
            parts.append("**Sources consultées (Légifrance)** — ✅ = citée dans la réponse\n" + "\n".join(lines))
            bad = unverified_citations(answer_text, prepared.sources)
            if bad:
                refs = ", ".join(str(b) for b in bad)
                parts.append(
                    f"⚠️ Référence(s) non retrouvée(s) dans les sources consultées, à vérifier : {refs}"
                )
        parts.append(DISCLAIMER)
        return "\n\n---\n" + "\n\n".join(parts)

    def answer(self, messages: list[dict], model: str = DEFAULT_STRATEGY, **overrides) -> Answer:
        p = self.prepare(messages, model, **overrides)
        t0 = time.perf_counter()
        text = self.llm.complete(p.messages)
        p.timings["generation_s"] = round(time.perf_counter() - t0, 3)
        return Answer(
            text=text,
            content=text + self.footer(p, text),
            sources=p.sources,
            citations=extract_citations(text),
            unverified=unverified_citations(text, p.sources) if p.sources else [],
            strategy=p.strategy.id,
            timings=p.timings,
        )

    def stream(self, prepared: Prepared) -> Iterator[str]:
        buf: list[str] = []
        for delta in self.llm.stream(prepared.messages):
            buf.append(delta)
            yield delta
        footer = self.footer(prepared, "".join(buf))
        if footer:
            yield footer
