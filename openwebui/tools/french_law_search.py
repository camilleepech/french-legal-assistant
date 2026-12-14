"""
title: French Law Search (LexFR)
author: lexfr
version: 0.1.0
license: MIT
description: Search official French legislation (Légifrance / LEGI) through the LexFR API, and fetch an article by number. Lets any tool-capable model in Open WebUI ground its answers on real articles.
"""

# Install: Open WebUI → Workspace → Tools → "+" → paste this file → Save.
# Then enable the tool on a model (Workspace → Models → edit → Tools) or per chat ("+" → tools).
# For small CPU models, set "Function Calling" to "Default" in the model's advanced params; "Native"
# works better with larger models that support tool calling (qwen2.5 ≥ 7B, mistral-small…).

from __future__ import annotations

import aiohttp
from pydantic import BaseModel, Field


class Tools:
    class Valves(BaseModel):
        LEXFR_URL: str = Field(default="http://lexfr-api:8000", description="LexFR API base URL")
        API_KEY: str = Field(default="lexfr", description="LEXFR_API_KEY (Bearer token)")
        TOP_K: int = Field(default=5, description="Number of articles returned")
        RERANK: bool = Field(default=True, description="Use the cross-encoder reranker (slower on CPU)")
        TIMEOUT: int = Field(default=120, description="HTTP timeout (s)")

    def __init__(self):
        self.valves = self.Valves()
        self.citation = False  # we emit our own citations (one per article)

    async def _post(self, path: str, payload: dict) -> dict:
        headers = {"Authorization": f"Bearer {self.valves.API_KEY}"} if self.valves.API_KEY else {}
        timeout = aiohttp.ClientTimeout(total=self.valves.TIMEOUT)
        async with aiohttp.ClientSession(timeout=timeout) as s:
            async with s.post(self.valves.LEXFR_URL.rstrip("/") + path, json=payload, headers=headers) as r:
                r.raise_for_status()
                return await r.json()

    async def _get(self, path: str, params: dict) -> dict:
        headers = {"Authorization": f"Bearer {self.valves.API_KEY}"} if self.valves.API_KEY else {}
        timeout = aiohttp.ClientTimeout(total=self.valves.TIMEOUT)
        async with aiohttp.ClientSession(timeout=timeout) as s:
            async with s.get(self.valves.LEXFR_URL.rstrip("/") + path, params=params, headers=headers) as r:
                r.raise_for_status()
                return await r.json()

    @staticmethod
    async def _emit_citations(emitter, results: list[dict]) -> None:
        if not emitter:
            return
        for r in results:
            await emitter(
                {
                    "type": "citation",
                    "data": {
                        "document": [r["text"]],
                        "metadata": [{"source": r["url"], "status": r.get("status", "")}],
                        "source": {"name": r["citation"], "url": r["url"]},
                    },
                }
            )

    @staticmethod
    def _format(results: list[dict]) -> str:
        if not results:
            return "Aucun article pertinent trouvé dans la base LEGI indexée."
        blocks = []
        for i, r in enumerate(results, 1):
            since = f" (en vigueur depuis le {r['start_date']})" if r.get("start_date") else ""
            blocks.append(f"[{i}] [{r['citation']}]{since}\n{r['url']}\n{r['text']}")
        return (
            "Articles officiels (Légifrance). Cite-les au format [Code, art. numéro] et n'invente aucune "
            "autre référence.\n\n" + "\n\n".join(blocks)
        )

    async def search_french_law(self, query: str, __event_emitter__=None) -> str:
        """
        Search the official French legal codes (Code du travail, Code civil, Code de la consommation,
        Code général des impôts…) and return the most relevant articles with their exact references.
        Use it for ANY question about French law before answering.
        :param query: the legal question or keywords, in French (e.g. "durée du préavis de licenciement")
        :return: the relevant articles, with citation, Légifrance link and text
        """
        if __event_emitter__:
            await __event_emitter__({"type": "status", "data": {"description": f"Recherche Légifrance : {query}", "done": False}})
        data = await self._post("/search", {"query": query, "top_k": self.valves.TOP_K, "rerank": self.valves.RERANK})
        results = data.get("results", [])
        await self._emit_citations(__event_emitter__, results)
        if __event_emitter__:
            await __event_emitter__({"type": "status", "data": {"description": f"{len(results)} article(s) trouvé(s)", "done": True}})
        return self._format(results)

    async def get_french_law_article(self, number: str, code: str = "", __event_emitter__=None) -> str:
        """
        Fetch the current text of a specific article of a French code.
        :param number: article number, e.g. "L1234-1", "1240", "4 B"
        :param code: code name, e.g. "Code du travail", "Code civil", "CGI" (optional but recommended)
        :return: the article text with its Légifrance link
        """
        params = {"number": number}
        if code:
            params["code"] = code
        data = await self._get("/articles", params)
        results = data.get("results", [])
        await self._emit_citations(__event_emitter__, [{**r, "text": r["text"]} for r in results])
        if not results:
            return f"Article {number} {code} introuvable dans la base indexée (numéro ou code incorrect, ou code non indexé)."
        return "\n\n".join(f"[{r['citation']}] ({r['status']})\n{r['url']}\n{r['text']}" for r in results)
