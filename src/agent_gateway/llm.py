"""Talking to the model. The agent depends only on the ChatModel protocol, so tests use a scripted fake
and the gateway (later) can put several providers behind the same interface."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Any          # normally a dict; whatever the model sent, validated by the tool layer


@dataclass(frozen=True)
class LLMReply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


class ChatModel(Protocol):
    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply: ...


def strip_thinking(text: str) -> str:
    """Qwen3 may write its reasoning before '</think>' even when thinking is off. Keep only the answer."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.replace("<think>", "").strip()


class OllamaChat:
    """Ollama's /api/chat with tool calling. Temperature 0 so runs are repeatable."""

    def __init__(self, base_url: str, model: str, timeout_s: float = 120.0,
                 transport: httpx.BaseTransport | None = None) -> None:
        self.model = model
        self._http = httpx.Client(base_url=base_url, timeout=timeout_s, transport=transport)

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        response = self._http.post("/api/chat", json={
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "think": False,
            "options": {"temperature": 0},
        })
        response.raise_for_status()
        message = response.json()["message"]
        calls = []
        for raw in message.get("tool_calls") or []:
            fn = raw.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):              # some models send arguments as a JSON string
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass                           # leave as-is; the tool layer reports it as invalid
            calls.append(ToolCall(name=fn.get("name", ""), arguments=args))
        return LLMReply(content=strip_thinking(message.get("content") or ""), tool_calls=calls)
