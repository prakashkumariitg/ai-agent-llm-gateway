"""Talking to models. The agent depends only on the ChatModel protocol; each provider is an adapter that translates
our message format to its own and back, and turns every failure into a ProviderError with a kind. The gateway
(gateway.py) puts several adapters behind the same protocol and decides what each kind of failure means."""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from agent_gateway.telemetry import instrument_http


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Any          # normally a dict; whatever the model sent, validated by the tool layer


@dataclass(frozen=True)
class Usage:
    """Token counts AS REPORTED BY THE PROVIDER (not our own estimate). None when it didn't say."""
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class LLMReply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    provider: str = ""      # which provider answered (set by the gateway): for debugging, audit and cost
    model: str = ""
    usage: Usage = field(default_factory=Usage)
    # set by the gateway for this model call: HTTP attempts incl. retries and failed providers, estimated cost
    # in rupees (provider prices from gateway.toml), and wall time
    attempts: int = 1
    cost_inr: float = 0.0
    latency_ms: float = 0.0


class ChatModel(Protocol):
    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply: ...


class LLMError(Exception):
    """Base class: the model couldn't give a reply."""


class Failure(enum.Enum):
    UNREACHABLE = "unreachable"       # connection refused / DNS / dropped connection: provider not there
    TIMEOUT = "timeout"               # connected, but no complete answer in time
    RATE_LIMITED = "rate_limited"     # 429: the provider's quota for us
    SERVER_ERROR = "server_error"     # 5xx: provider-side, often brief
    MISCONFIGURED = "misconfigured"   # 401/403 bad key, 404 unknown model: OUR config for THIS provider
    BAD_REQUEST = "bad_request"       # other 4xx: OUR request is malformed; another provider would reject it too
    BAD_RESPONSE = "bad_response"     # 200 but not the shape we expect

    @property
    def retryable(self) -> bool:
        """Likely to succeed on the same provider after a short wait."""
        return self in (Failure.SERVER_ERROR, Failure.RATE_LIMITED)

    @property
    def provider_at_fault(self) -> bool:
        """Says the provider can't serve us: try the next one, and count it against this one's breaker.
        A bad request is our bug: surface it instead of hiding it behind a fallback."""
        return self is not Failure.BAD_REQUEST


class ProviderError(LLMError):
    def __init__(self, provider: str, kind: Failure, detail: str, retry_after_s: float | None = None) -> None:
        super().__init__(f"{provider}: {kind.value}: {detail}")
        self.provider = provider
        self.kind = kind
        self.detail = detail
        self.retry_after_s = retry_after_s


def strip_thinking(text: str) -> str:
    """Qwen3 may write its reasoning before '</think>' even when thinking is off. Keep only the answer."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.replace("<think>", "").strip()


def parse_arguments(args: Any) -> Any:
    """Some providers send tool arguments as a JSON string, others as an object. Normalise to an object here, in
    the adapter layer, so nothing above it knows the difference. Unparseable strings are left as-is: the tool
    layer reports them as invalid and the agent asks the model to correct itself."""
    if isinstance(args, str):
        try:
            return json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            return args
    return args


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None                                # an HTTP date: treat as unknown


def post_json(http: httpx.Client, provider: str, path: str, body: dict) -> dict:
    """POST and classify every way it can fail. Shared by all adapters, so all providers fail the same way."""
    try:
        response = http.post(path, json=body)
    except (httpx.ConnectError, httpx.ConnectTimeout) as e:
        raise ProviderError(provider, Failure.UNREACHABLE, type(e).__name__) from e
    except httpx.TimeoutException as e:
        raise ProviderError(provider, Failure.TIMEOUT, type(e).__name__) from e
    except httpx.TransportError as e:              # connection dropped mid-answer, protocol errors
        raise ProviderError(provider, Failure.UNREACHABLE, type(e).__name__) from e

    status = response.status_code
    snippet = response.text[:200]
    if status == 429:
        raise ProviderError(provider, Failure.RATE_LIMITED, snippet, _retry_after(response))
    if status in (401, 403, 404):
        raise ProviderError(provider, Failure.MISCONFIGURED, f"HTTP {status} {snippet}")
    if status == 408:
        raise ProviderError(provider, Failure.TIMEOUT, "HTTP 408")
    if 400 <= status < 500:
        raise ProviderError(provider, Failure.BAD_REQUEST, f"HTTP {status} {snippet}")
    if status >= 500:
        raise ProviderError(provider, Failure.SERVER_ERROR, f"HTTP {status} {snippet}",
                            _retry_after(response))
    try:
        return response.json()
    except ValueError as e:
        raise ProviderError(provider, Failure.BAD_RESPONSE, f"not JSON: {snippet}") from e


def timeouts(connect_s: float, total_s: float) -> httpx.Timeout:
    """Short connect timeout (is it even there? find out fast), long read timeout (generation is slow)."""
    return httpx.Timeout(total_s, connect=connect_s)


class OllamaChat:
    """Ollama's native /api/chat with tool calling. Our message format IS Ollama's, so little translation.
    Temperature 0 so runs are repeatable."""

    def __init__(self, base_url: str, model: str, timeout_s: float = 120.0, connect_timeout_s: float = 2.0,
                 transport: httpx.BaseTransport | None = None, name: str = "ollama") -> None:
        self.name = name
        self.model = model
        self._http = instrument_http(httpx.Client(base_url=base_url,
                                                  timeout=timeouts(connect_timeout_s, timeout_s),
                                                  transport=transport))

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        data = post_json(self._http, self.name, "/api/chat", {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "think": False,
            "options": {"temperature": 0},
        })
        try:
            message = data["message"]
            calls = [ToolCall(name=raw.get("function", {}).get("name", ""),
                              arguments=parse_arguments(raw.get("function", {}).get("arguments", {})))
                     for raw in message.get("tool_calls") or []]
            # Ollama reports prompt_eval_count (input) and eval_count (output); durations are in nanoseconds
            usage = Usage(data.get("prompt_eval_count"), data.get("eval_count"))
            return LLMReply(content=strip_thinking(message.get("content") or ""), tool_calls=calls, usage=usage)
        except (KeyError, TypeError, AttributeError) as e:
            raise ProviderError(self.name, Failure.BAD_RESPONSE, f"unexpected shape: {e!r}") from e
