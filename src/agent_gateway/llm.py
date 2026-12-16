"""Talking to models. The agent depends only on the ChatModel protocol; each provider is an adapter that translates
our message format to its own and back, and turns every failure into a ProviderError with a kind. The gateway
(gateway.py) puts several adapters behind the same protocol and decides what each kind of failure means."""

from __future__ import annotations

import enum
import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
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
    first_token_ms: float | None = None     # streamed calls only: when the first visible text was handed on


TextSink = Callable[[str], None]            # receives each piece of visible answer text as it arrives


class ChatModel(Protocol):
    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply: ...


class StreamingChatModel(ChatModel, Protocol):
    def chat_stream(self, messages: list[dict], tools: list[dict], on_text: TextSink) -> LLMReply:
        """Like chat(), but hands each piece of visible text to on_text as it arrives. Returns the complete
        reply at the end (tool calls are only ever acted on once complete)."""
        ...


class LLMError(Exception):
    """Base class: the model couldn't give a reply."""


class StreamCutOff(LLMError):
    """A provider failed AFTER part of the answer reached the user. Not retried, no fallback: a second model can't
    continue the first one's sentence, and splicing two answers would mislead. The caller says it was cut off."""

    def __init__(self, provider: str, cause: LLMError, shown: str) -> None:
        super().__init__(f"{provider}: answer cut off after {len(shown)} characters: {cause}")
        self.provider = provider
        self.cause = cause
        self.shown = shown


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


def _transport_error(provider: str, e: httpx.HTTPError) -> ProviderError:
    if isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout)):
        return ProviderError(provider, Failure.UNREACHABLE, type(e).__name__)
    if isinstance(e, httpx.TimeoutException):
        return ProviderError(provider, Failure.TIMEOUT, type(e).__name__)
    return ProviderError(provider, Failure.UNREACHABLE, type(e).__name__)   # dropped mid-answer, protocol errors


def _check_status(provider: str, response: httpx.Response) -> None:
    """Raise the classified error for a non-2xx answer. The body must already have been read."""
    status = response.status_code
    if status < 400:
        return
    snippet = response.text[:200]
    if status == 429:
        raise ProviderError(provider, Failure.RATE_LIMITED, snippet, _retry_after(response))
    if status in (401, 403, 404):
        raise ProviderError(provider, Failure.MISCONFIGURED, f"HTTP {status} {snippet}")
    if status == 408:
        raise ProviderError(provider, Failure.TIMEOUT, "HTTP 408")
    if 400 <= status < 500:
        raise ProviderError(provider, Failure.BAD_REQUEST, f"HTTP {status} {snippet}")
    raise ProviderError(provider, Failure.SERVER_ERROR, f"HTTP {status} {snippet}", _retry_after(response))


def post_json(http: httpx.Client, provider: str, path: str, body: dict) -> dict:
    """POST and classify every way it can fail. Shared by all adapters, so all providers fail the same way."""
    try:
        response = http.post(path, json=body)
    except httpx.HTTPError as e:
        raise _transport_error(provider, e) from e
    _check_status(provider, response)
    try:
        return response.json()
    except ValueError as e:
        raise ProviderError(provider, Failure.BAD_RESPONSE, f"not JSON: {response.text[:200]}") from e


class _Watchdog:
    """Two different waits in one stream: the first chunk may take long (the model loads, reads the prompt), but
    once chunks flow a long gap means the stream is dead. httpx fixes one read timeout per request, so a second
    thread enforces both: when the current deadline passes it shuts the socket down, which ends a blocked read.

    shutdown(), not just close(): closing a socket from another thread wakes a blocked recv() on Windows but NOT
    on Linux, where the reader would wait on (found by CI: the test passed on Windows, hung 10 s on Linux)."""

    def __init__(self, response: httpx.Response, first_chunk_s: float, stall_s: float) -> None:
        self.response, self.stall_s = response, stall_s
        self.deadline = time.monotonic() + first_chunk_s
        self.fired: str | None = None              # "first_chunk" | "stall"
        self.got_chunk = False
        self._done = False
        self._wake = threading.Event()             # set when the deadline gets EARLIER (first chunk) or on stop
        self._thread = threading.Thread(target=self._watch, name="stream-watchdog", daemon=True)
        self._thread.start()

    def chunk(self) -> None:
        first = not self.got_chunk
        self.got_chunk = True
        self.deadline = time.monotonic() + self.stall_s
        if first:
            # The deadline just moved EARLIER (60 s first-chunk wait -> 10 s stall wait): wake the watcher, or it
            # would sleep on until the old deadline. Later chunks only move it later; the watcher re-checks then.
            self._wake.set()

    def _watch(self) -> None:
        while not self._done:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                self.fired = "stall" if self.got_chunk else "first_chunk"
                self._interrupt()
                return
            self._wake.wait(remaining)
            self._wake.clear()

    def _interrupt(self) -> None:
        stream = self.response.extensions.get("network_stream")       # absent for in-memory test transports
        sock = stream.get_extra_info("socket") if stream is not None else None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)    # the blocked recv() returns at once, on every OS
            except OSError:
                pass                               # already closed by the other side
        self.response.close()

    def stop(self) -> None:
        self._done = True
        self._wake.set()


@contextmanager
def stream_lines(http: httpx.Client, provider: str, path: str, body: dict, first_chunk_s: float,
                 stall_s: float) -> Iterator[Iterator[str]]:
    """POST and yield the response's lines as they arrive, with the same error classification as post_json.
    Deadlines: first_chunk_s until the first line, then stall_s between lines; either one passing is a TIMEOUT."""
    try:
        with http.stream("POST", path, json=body) as response:
            if response.status_code >= 400:
                response.read()
                _check_status(provider, response)
            dog = _Watchdog(response, first_chunk_s, stall_s)

            def lines() -> Iterator[str]:
                try:
                    for line in response.iter_lines():
                        if dog.fired:
                            break
                        dog.chunk()
                        if line:
                            yield line
                except (httpx.HTTPError, httpx.StreamError) as e:
                    if not dog.fired:
                        raise _transport_error(provider, e) from e
                if dog.fired:
                    wait = "no first chunk" if dog.fired == "first_chunk" else "stream stalled"
                    raise ProviderError(provider, Failure.TIMEOUT, wait)
            try:
                yield lines()
            finally:
                dog.stop()
    except httpx.HTTPError as e:
        raise _transport_error(provider, e) from e


def json_line(provider: str, line: str) -> dict:
    try:
        data = json.loads(line)
    except ValueError as e:
        raise ProviderError(provider, Failure.BAD_RESPONSE, f"not JSON: {line[:200]}") from e
    if not isinstance(data, dict):
        raise ProviderError(provider, Failure.BAD_RESPONSE, f"not an object: {line[:200]}")
    if data.get("error"):                          # both Ollama and OpenAI-style servers report late errors in-band
        raise ProviderError(provider, Failure.SERVER_ERROR, f"error in stream: {str(data['error'])[:200]}")
    return data


class ThinkFilter:
    """The streaming half of strip_thinking: hold text back while it is, or may become, a <think>...</think> block
    at the start of the reply; after that, pass text straight through. Leading whitespace is dropped.
    Reasoning WITHOUT tags can't be recognised until the end of a reply, so adapters ask servers that can to
    put reasoning in a separate field (Ollama: think=true) and never forward that field."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self._held = ""
        self._passing = False

    def feed(self, piece: str) -> str:
        if self._passing:
            return piece
        self._held += piece
        text = self._held.lstrip()
        if self.CLOSE in text:
            text = text.split(self.CLOSE, 1)[1].lstrip()
            if not text:
                self._held = ""                    # block finished; keep holding whitespace
                return ""
        elif not text or text.startswith(self.OPEN) or self.OPEN.startswith(text):
            return ""                              # empty, inside a block, or maybe the start of "<think>"
        self._passing = True
        self._held = ""
        return text


def timeouts(connect_s: float, total_s: float) -> httpx.Timeout:
    """Short connect timeout (is it even there? find out fast), long read timeout (generation is slow)."""
    return httpx.Timeout(total_s, connect=connect_s)


class OllamaChat:
    """Ollama's native /api/chat with tool calling. Our message format IS Ollama's, so little translation.
    Temperature 0 so runs are repeatable."""

    def __init__(self, base_url: str, model: str, timeout_s: float = 120.0, connect_timeout_s: float = 2.0,
                 transport: httpx.BaseTransport | None = None, name: str = "ollama",
                 first_chunk_timeout_s: float = 60.0, stall_timeout_s: float = 10.0) -> None:
        self.name = name
        self.model = model
        self.first_chunk_timeout_s, self.stall_timeout_s = first_chunk_timeout_s, stall_timeout_s
        self._http = instrument_http(httpx.Client(base_url=base_url,
                                                  timeout=timeouts(connect_timeout_s, timeout_s),
                                                  transport=transport))

    def _body(self, messages: list[dict], tools: list[dict], stream: bool) -> dict:
        # think=True does NOT switch reasoning on: qwen3:4b (Thinking-2507) always reasons, its template opens the
        # block itself. It makes Ollama return the reasoning in message.thinking instead of mixed into content,
        # which we never read: the content is then only the answer, which matters most when streaming it.
        return {"model": self.model, "messages": messages, "tools": tools, "stream": stream, "think": True,
                "options": {"temperature": 0}}

    def chat_stream(self, messages: list[dict], tools: list[dict], on_text: TextSink) -> LLMReply:
        """NDJSON: one JSON object per line, text in message.content, the totals in the last object (done=true)."""
        content: list[str] = []
        calls: list[ToolCall] = []
        usage: Usage | None = None
        visible = ThinkFilter()
        with stream_lines(self._http, self.name, "/api/chat", self._body(messages, tools, True),
                          self.first_chunk_timeout_s, self.stall_timeout_s) as lines:
            for line in lines:
                data = json_line(self.name, line)
                message = data.get("message") or {}
                piece = message.get("content") or ""
                if piece:
                    content.append(piece)
                    if shown := visible.feed(piece):
                        on_text(shown)
                for raw in message.get("tool_calls") or []:      # Ollama sends each call whole
                    fn = raw.get("function") or {}
                    calls.append(ToolCall(name=fn.get("name", ""), arguments=parse_arguments(fn.get("arguments", {}))))
                if data.get("done"):
                    usage = Usage(data.get("prompt_eval_count"), data.get("eval_count"))
        if usage is None:                          # the connection closed cleanly but the answer never finished
            raise ProviderError(self.name, Failure.BAD_RESPONSE, "stream ended before done")
        return LLMReply(content=strip_thinking("".join(content)), tool_calls=calls, usage=usage)

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        data = post_json(self._http, self.name, "/api/chat", self._body(messages, tools, False))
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
