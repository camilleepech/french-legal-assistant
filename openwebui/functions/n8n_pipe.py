"""
title: LexFR via n8n (pipe)
author: lexfr
version: 0.1.0
license: MIT
description: Exposes an n8n workflow as a model in Open WebUI. The chat is POSTed to an n8n webhook (workflow n8n/workflows/lexfr_chat_webhook.json) and the workflow's `output` field is shown as the answer.
"""

# Install: Admin Panel → Functions → "+" → paste → Save → enable. A model "LexFR via n8n" appears.
# Prerequisite: import and ACTIVATE the n8n workflow "LexFR – chat webhook" (production URL /webhook/…).

from __future__ import annotations

import aiohttp
from pydantic import BaseModel, Field


class Pipe:
    class Valves(BaseModel):
        N8N_WEBHOOK_URL: str = Field(default="http://n8n:5678/webhook/lexfr-chat")
        N8N_BEARER_TOKEN: str = Field(default="", description="optional, if the webhook uses header auth")
        LEXFR_MODEL: str = Field(default="lexfr", description="strategy the workflow should use")
        TIMEOUT: int = Field(default=900, description="seconds (CPU inference is slow)")

    def __init__(self):
        self.valves = self.Valves()
        self.name = "LexFR via n8n"

    async def pipe(self, body: dict, __user__: dict | None = None, __event_emitter__=None) -> str:
        messages = [m for m in body.get("messages", []) if m.get("role") in {"user", "assistant"}]
        if not messages:
            return "Aucune question reçue."
        question = messages[-1].get("content", "")
        if isinstance(question, list):
            question = " ".join(p.get("text", "") for p in question if isinstance(p, dict))
        if __event_emitter__:
            await __event_emitter__({"type": "status", "data": {"description": "Workflow n8n en cours…", "done": False}})

        headers = {"Authorization": f"Bearer {self.valves.N8N_BEARER_TOKEN}"} if self.valves.N8N_BEARER_TOKEN else {}
        payload = {"chatInput": question, "messages": messages, "model": self.valves.LEXFR_MODEL,
                   "user": (__user__ or {}).get("email", "")}
        try:
            timeout = aiohttp.ClientTimeout(total=self.valves.TIMEOUT)
            async with aiohttp.ClientSession(timeout=timeout) as s:
                async with s.post(self.valves.N8N_WEBHOOK_URL, json=payload, headers=headers) as r:
                    r.raise_for_status()
                    data = await r.json(content_type=None)
        except Exception as e:
            return f"❌ Erreur en appelant n8n ({self.valves.N8N_WEBHOOK_URL}) : {e}"
        finally:
            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": "Terminé", "done": True}})

        if isinstance(data, list):  # n8n may wrap items in a list
            data = data[0] if data else {}
        return data.get("output") or str(data)
