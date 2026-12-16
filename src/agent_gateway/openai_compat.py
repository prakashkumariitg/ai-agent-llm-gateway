"""Adapter for OpenAI-compatible chat APIs (POST {base}/chat/completions). Most cloud providers (Groq, Gemini's
compatible endpoint, OpenRouter, ...) and Ollama's own /v1 endpoint speak this shape.

Our internal history is Ollama-shaped, so this adapter translates both ways:
- assistant tool calls get ids and their arguments become JSON STRINGS (the OpenAI format requires both);
- each tool result is linked back to its call with tool_call_id (we only have tool_name, so results are matched to
  the preceding assistant message's calls in order: the agent always appends them in that order);
- the reply's string arguments are parsed back into objects (parse_arguments).
Because the WHOLE history is translated on every call, the gateway can switch providers mid-conversation.

Streaming (SSE): lines "data: {chunk}", ending with "data: [DONE]". Text arrives in choices[0].delta.content; a
tool call arrives in FRAGMENTS (delta.tool_calls[i], arguments a piece of a JSON string at a time), so fragments are
joined per index and parsed only when the stream ends. A server's separate reasoning field is never forwarded.
"""

from __future__ import annotations

import json

import httpx

from agent_gateway.llm import (
    Failure,
    LLMReply,
    ProviderError,
    TextSink,
    ThinkFilter,
    ToolCall,
    Usage,
    json_line,
    parse_arguments,
    post_json,
    stream_lines,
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
                 name: str = "openai_compatible", first_chunk_timeout_s: float = 60.0,
                 stall_timeout_s: float = 10.0) -> None:
        self.name = name
        self.model = model
        self.first_chunk_timeout_s, self.stall_timeout_s = first_chunk_timeout_s, stall_timeout_s
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = instrument_http(httpx.Client(base_url=base_url.rstrip("/") + "/", headers=headers,
                                                  timeout=timeouts(connect_timeout_s, timeout_s),
                                                  transport=transport))

    def _body(self, messages: list[dict], tools: list[dict], stream: bool) -> dict:
        body: dict = {"model": self.model, "messages": to_openai_messages(messages), "temperature": 0,
                      "stream": stream}
        if stream:
            body["stream_options"] = {"include_usage": True}   # otherwise streamed replies report no tokens
        if tools:
            body["tools"] = tools                  # our schemas are already {"type": "function", ...}
        return body

    def chat_stream(self, messages: list[dict], tools: list[dict], on_text: TextSink) -> LLMReply:
        content: list[str] = []
        fragments: dict[int, dict[str, str]] = {}  # tool call index -> joined name and arguments so far
        usage = Usage()
        finished = False
        visible = ThinkFilter()
        with stream_lines(self._http, self.name, "chat/completions", self._body(messages, tools, True),
                          self.first_chunk_timeout_s, self.stall_timeout_s) as lines:
            for line in lines:
                if not line.startswith("data:"):   # SSE comments (": keep-alive"), event names
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    finished = True
                    break
                data = json_line(self.name, payload)
                if data.get("usage"):              # the last chunk when include_usage is on (empty choices)
                    usage = Usage(data["usage"].get("prompt_tokens"), data["usage"].get("completion_tokens"))
                for choice in data.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece = delta.get("content") or ""
                    if piece:
                        content.append(piece)
                        if shown := visible.feed(piece):
                            on_text(shown)
                    for frag in delta.get("tool_calls") or []:
                        slot = fragments.setdefault(int(frag.get("index", 0)), {"name": "", "arguments": ""})
                        fn = frag.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["arguments"] += fn.get("arguments") or ""
                    if choice.get("finish_reason"):
                        finished = True
        if not finished:
            raise ProviderError(self.name, Failure.BAD_RESPONSE, "stream ended before the reply finished")
        calls = [ToolCall(name=f["name"], arguments=parse_arguments(f["arguments"]))
                 for _, f in sorted(fragments.items())]
        return LLMReply(content=strip_thinking("".join(content)), tool_calls=calls, usage=usage)

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        data = post_json(self._http, self.name, "chat/completions", self._body(messages, tools, False))
        try:
            message = data["choices"][0]["message"]
            calls = [ToolCall(name=c["function"]["name"], arguments=parse_arguments(c["function"].get("arguments")))
                     for c in message.get("tool_calls") or []]
            u = data.get("usage") or {}
            usage = Usage(u.get("prompt_tokens"), u.get("completion_tokens"))
            return LLMReply(content=strip_thinking(message.get("content") or ""), tool_calls=calls, usage=usage)
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(self.name, Failure.BAD_RESPONSE, f"unexpected shape: {e!r}") from e
