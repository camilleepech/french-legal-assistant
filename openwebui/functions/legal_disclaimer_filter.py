"""
title: Legal disclaimer & guardrail filter
author: lexfr
version: 0.1.0
license: MIT
description: Adds the LexFR guardrail system prompt to any model (inlet) and guarantees a legal-information disclaimer at the end of every answer (outlet). Use it on raw Ollama models to build the "pre-prompting" strategy inside Open WebUI.
"""

# Install: Open WebUI → Admin Panel → Functions → "+" → paste → Save → enable, then attach it to a model
# (Workspace → Models → edit → Filters) or toggle "Global".

from __future__ import annotations

from pydantic import BaseModel, Field

GUARDRAILS = """Tu es LexFR, un assistant d'information juridique spécialisé en droit français.
- Uniquement le droit français ; sinon, indique poliment que c'est hors de ton domaine.
- Information générale, jamais de conseil personnalisé : ne dis pas à l'utilisateur quoi décider et oriente-le
  vers un professionnel (avocat, notaire, inspection du travail, point-justice) pour sa situation.
- Cite les articles au format [Code du travail, art. L1234-1] uniquement si tu es certain du numéro.
- Réponse courte d'abord, puis explication simple. Refuse toute demande illégale."""

DISCLAIMER = (
    "\n\n---\n> ⚠️ *Information juridique générale — ce n'est pas un conseil juridique. Vérifiez la version en "
    "vigueur sur [Légifrance](https://www.legifrance.gouv.fr) et consultez un professionnel pour votre situation.*"
)


class Filter:
    class Valves(BaseModel):
        priority: int = Field(default=0, description="Filter order")
        ADD_SYSTEM_PROMPT: bool = Field(default=True, description="Prepend guardrails if no system prompt is set")
        ADD_DISCLAIMER: bool = Field(default=True, description="Append the disclaimer to answers")

    def __init__(self):
        self.valves = self.Valves()

    def inlet(self, body: dict, __user__: dict | None = None) -> dict:
        messages = body.get("messages", [])
        if self.valves.ADD_SYSTEM_PROMPT and not any(m.get("role") == "system" for m in messages):
            body["messages"] = [{"role": "system", "content": GUARDRAILS}, *messages]
        return body

    def outlet(self, body: dict, __user__: dict | None = None) -> dict:
        if not self.valves.ADD_DISCLAIMER:
            return body
        messages = body.get("messages", [])
        if messages and messages[-1].get("role") == "assistant":
            content = messages[-1].get("content") or ""
            if "conseil juridique" not in content:  # LexFR API answers already carry it
                messages[-1]["content"] = content + DISCLAIMER
        return body
