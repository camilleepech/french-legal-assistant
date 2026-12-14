"""Thin wrapper around any OpenAI-compatible chat endpoint (Ollama, Mistral API, OpenAI, vLLM…)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from ..config import Settings


class ChatLLM(Protocol):
    def complete(self, messages: list[dict], **kw) -> str: ...

    def stream(self, messages: list[dict], **kw) -> Iterator[str]: ...


class OpenAIChat:
    def __init__(self, settings: Settings, model: str | None = None):
        from openai import OpenAI

        self.client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key, timeout=settings.llm_timeout)
        self.model = model or settings.llm_model
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens

    def _args(self, messages: list[dict], kw: dict) -> dict:
        return {
            "model": kw.get("model") or self.model,
            "messages": messages,
            "temperature": kw.get("temperature", self.temperature),
            "max_tokens": kw.get("max_tokens", self.max_tokens),
        }

    def complete(self, messages: list[dict], **kw) -> str:
        resp = self.client.chat.completions.create(**self._args(messages, kw))
        return resp.choices[0].message.content or ""

    def stream(self, messages: list[dict], **kw) -> Iterator[str]:
        for event in self.client.chat.completions.create(**self._args(messages, kw), stream=True):
            if event.choices and event.choices[0].delta and event.choices[0].delta.content:
                yield event.choices[0].delta.content
