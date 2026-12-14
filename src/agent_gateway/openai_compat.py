"""Adapter for OpenAI-compatible chat APIs (POST {base}/chat/completions). Most cloud providers (Groq, Gemini's
compatible endpoint, OpenRouter, ...) and Ollama's own /v1 endpoint speak this shape.

Our internal history is Ollama-shaped, so this adapter translates both ways:
- assistant tool calls get ids and their arguments become JSON STRINGS (the OpenAI format requires both);
- each tool result is linked back to its call with tool_call_id (we only have tool_name, so results are matched to
  the preceding assistant message's calls in order: the agent always appends them in that order);
- the reply's string arguments are parsed back into objects (parse_arguments).
Because the WHOLE history is translated on every call, the gateway can switch providers mid-conversation.
"""

from __future__ import annotations

import json

import httpx

from agent_gateway.llm import (
    Failure,
    LLMReply,
    ProviderError,
    ToolCall,
    Usage,
    parse_arguments,
    post_json,
    strip_thinking,
    timeouts,
)
from agent_gateway.telemetry import instrument_http


def to_openai_messages(messages: list[dict]) -> list[dict]:
    out: list[dict] = []
    pending_ids: list[str] = []                    # ids of the last assistant message's calls, not yet answered
    for i, m in enumerate(messages):
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            pending_ids = []
            for j, c in enumerate(m["tool_calls"]):
                fn = c.get("function", {})
                call_id = c.get("id") or f"call_{i}_{j}"
                pending_ids.append(call_id)
                args = fn.get("arguments", {})
                calls.append({"id": call_id, "type": "function",
                              "function": {"name": fn.get("name", ""),
                                           "arguments": args if isinstance(args, str)
                                           else json.dumps(args, ensure_ascii=False)}})
            out.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": calls})
        elif role == "tool":
            call_id = m.get("tool_call_id") or (pending_ids.pop(0) if pending_ids else f"call_orphan_{i}")
            out.append({"role": "tool", "tool_call_id": call_id, "content": m.get("content", "")})
        else:
            out.append({"role": role, "content": m.get("content", "")})
    return out


class OpenAICompatChat:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout_s: float = 60.0,
                 connect_timeout_s: float = 2.0, transport: httpx.BaseTransport | None = None,
                 name: str = "openai_compatible") -> None:
        self.name = name
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = instrument_http(httpx.Client(base_url=base_url.rstrip("/") + "/", headers=headers,
                                                  timeout=timeouts(connect_timeout_s, timeout_s),
                                                  transport=transport))

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        body: dict = {"model": self.model, "messages": to_openai_messages(messages), "temperature": 0,
                      "stream": False}
        if tools:
            body["tools"] = tools                  # our schemas are already {"type": "function", ...}
        data = post_json(self._http, self.name, "chat/completions", body)
        try:
            message = data["choices"][0]["message"]
            calls = [ToolCall(name=c["function"]["name"], arguments=parse_arguments(c["function"].get("arguments")))
                     for c in message.get("tool_calls") or []]
            u = data.get("usage") or {}
            usage = Usage(u.get("prompt_tokens"), u.get("completion_tokens"))
            return LLMReply(content=strip_thinking(message.get("content") or ""), tool_calls=calls, usage=usage)
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(self.name, Failure.BAD_RESPONSE, f"unexpected shape: {e!r}") from e
