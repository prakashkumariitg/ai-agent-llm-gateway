"""The LLM gateway: several providers behind one ChatModel, tried in order.

For each provider: circuit breaker open? skip it. Otherwise call it; brief failures (5xx, short 429) are retried
with exponential backoff and jitter; failures that mean "this provider can't serve us" move on to the next
provider; a bad request (our bug) is raised at once, because another provider would reject it too.

Same ideas as the ledger's risk-service client (ledger ADR 0007), with LLM-sized numbers: calls take seconds, so
one or two short retries are affordable; a chat completion has no side effects, so retrying it is safe (the agent,
not the model, executes tools, and ledger POSTs carry idempotency keys).

Streaming (chat_stream) follows the same policy until the first visible text reaches the caller, and none after:
from then on a failure raises StreamCutOff (counted against the provider's breaker) instead of retrying or falling
back, because the user has already read part of one model's answer.
"""

from __future__ import annotations

import logging
import os
import random
import re
import threading
import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from opentelemetry.trace import SpanKind, StatusCode

from agent_gateway.llm import (
    ChatModel,
    Failure,
    LLMError,
    LLMReply,
    OllamaChat,
    ProviderError,
    StreamCutOff,
    TextSink,
    Usage,
)
from agent_gateway.openai_compat import OpenAICompatChat
from agent_gateway.telemetry import (
    GEN_AI_INPUT_TOKENS,
    GEN_AI_OPERATION,
    GEN_AI_OUTPUT_TOKENS,
    GEN_AI_PROVIDER,
    GEN_AI_REQUEST_MODEL,
    TRACER,
)

log = logging.getLogger("agent_gateway.gateway")


class AllProvidersFailed(LLMError):
    def __init__(self, failures: list[tuple[str, str]]) -> None:
        super().__init__("all providers failed: " + ", ".join(f"{p}={why}" for p, why in failures))
        self.failures = failures


class CircuitBreaker:
    """CLOSED → (N failures in a row) → OPEN → (cool-down) → HALF_OPEN: one trial → CLOSED or OPEN again.
    A Python port of the ledger's breaker; a Lock plays the role of Java's synchronized."""

    CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"

    def __init__(self, failures: int, open_for_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.failure_threshold = failures
        self.open_for_s = open_for_s
        self.clock = clock
        self.state = self.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._trial = False
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            if self.state == self.CLOSED:
                return True
            if self.state == self.OPEN:
                if self.clock() - self._opened_at < self.open_for_s:
                    return False
                self.state = self.HALF_OPEN
            if self._trial:                        # HALF_OPEN with a trial already in flight
                return False
            self._trial = True
            return True

    def on_success(self) -> None:
        with self._lock:
            self.state, self._failures, self._trial = self.CLOSED, 0, False

    def on_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self.state == self.HALF_OPEN or self._failures >= self.failure_threshold:
                self.state, self._opened_at, self._failures, self._trial = self.OPEN, self.clock(), 0, False

    def on_ignored(self) -> None:
        """The call says nothing about provider health (our bad request): free the trial slot, change nothing."""
        with self._lock:
            self._trial = False


@dataclass(frozen=True)
class RetryPolicy:
    attempts: int = 3                  # per provider, including the first try
    base_s: float = 0.5
    cap_s: float = 4.0
    max_retry_after_s: float = 5.0     # a longer Retry-After than this: fall back instead of waiting

    def backoff(self, attempt: int, rand: Callable[[], float]) -> float:
        """Exponential (0.5, 1, 2, 4 ... capped) times jitter in [0.5, 1): spreads clients' retries apart."""
        return min(self.cap_s, self.base_s * 2 ** attempt) * (0.5 + rand() / 2)


@dataclass
class Provider:
    name: str
    client: ChatModel
    model: str
    breaker: CircuitBreaker
    price_in_inr_per_million: float = 0.0      # from gateway.toml; 0 for the local model (it costs GPU time)
    price_out_inr_per_million: float = 0.0

    def cost_inr(self, usage: Usage) -> float:
        return ((usage.input_tokens or 0) * self.price_in_inr_per_million
                + (usage.output_tokens or 0) * self.price_out_inr_per_million) / 1_000_000


class _Shown:
    """Passes visible text on to the caller and remembers that some was shown (and when the first piece was)."""

    def __init__(self, on_text: TextSink, started: float) -> None:
        self.on_text, self.started = on_text, started
        self.pieces: list[str] = []
        self.first_token_ms: float | None = None

    def __call__(self, piece: str) -> None:
        if self.first_token_ms is None:
            self.first_token_ms = (time.perf_counter() - self.started) * 1000
        self.pieces.append(piece)
        self.on_text(piece)

    @property
    def any(self) -> bool:
        return bool(self.pieces)


Call = Callable[[ChatModel], LLMReply]          # one request to one provider's client


class FallbackChat:
    """A ChatModel that tries its providers in order. Records which one answered on every reply."""

    def __init__(self, providers: list[Provider], retry: RetryPolicy = RetryPolicy(),
                 sleep: Callable[[float], None] = time.sleep, rand: Callable[[], float] = random.random) -> None:
        if not providers:
            raise ValueError("the gateway needs at least one provider")
        self.providers = providers
        self.retry = retry
        self.sleep = sleep
        self.rand = rand

    @property
    def model(self) -> str:
        return " → ".join(f"{p.name}:{p.model}" for p in self.providers)

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        """One model call for the agent: a span 'llm.chat' with one child span per HTTP attempt (retries and
        fallbacks included), so a trace shows what each call really cost."""
        return self._observed(lambda client: client.chat(messages, tools), None, time.perf_counter())

    def chat_stream(self, messages: list[dict], tools: list[dict], on_text: TextSink) -> LLMReply:
        """chat(), streamed: visible text goes to on_text as it arrives. Retries and fallback only while nothing
        has been shown; after that a failure is a StreamCutOff."""
        started = time.perf_counter()
        shown = _Shown(on_text, started)
        return self._observed(lambda client: client.chat_stream(messages, tools, shown), shown, started)

    def _observed(self, call: Call, shown: _Shown | None, started: float) -> LLMReply:
        attempts = [0]                             # per call, not on self: the gateway is shared between requests
        with TRACER.start_as_current_span("llm.chat") as span:
            try:
                reply = self._chat(call, shown, attempts)
            except LLMError as e:
                span.set_status(StatusCode.ERROR, type(e).__name__)
                span.set_attribute("llm.attempts", attempts[0])
                raise
            span.set_attribute("llm.attempts", attempts[0])
            span.set_attribute(GEN_AI_PROVIDER, reply.provider)
            first = shown.first_token_ms if shown else None
            if first is not None:
                span.set_attribute("llm.time_to_first_token_ms", round(first, 1))
            return replace(reply, attempts=attempts[0], first_token_ms=first,
                           latency_ms=(time.perf_counter() - started) * 1000)

    def _chat(self, call: Call, shown: _Shown | None, attempts: list[int]) -> LLMReply:
        failures: list[tuple[str, str]] = []
        for p in self.providers:
            if not p.breaker.allow():
                failures.append((p.name, "circuit_open"))
                continue
            try:
                reply = self._call_with_retries(p, call, shown, attempts)
            except ProviderError as e:
                if shown is not None and shown.any:
                    # Part of this provider's answer is on the user's screen: no retry, no other model.
                    p.breaker.on_failure()
                    log.warning("provider %s failed mid-answer (%s): answer cut off", p.name, e.kind.value)
                    raise StreamCutOff(p.name, e, "".join(shown.pieces)) from e
                if not e.kind.provider_at_fault:
                    p.breaker.on_ignored()
                    log.error("request rejected by %s (our bug? not falling back): %s", p.name, e.detail)
                    raise
                p.breaker.on_failure()
                failures.append((p.name, e.kind.value))
                log.warning("provider %s failed (%s), trying the next one%s", p.name, e.kind.value,
                            "; circuit OPEN" if p.breaker.state == CircuitBreaker.OPEN else "")
                continue
            except Exception:                      # an adapter bug must not leave a trial slot taken forever
                p.breaker.on_failure()
                raise
            p.breaker.on_success()
            if failures:
                log.warning("answered by fallback provider %s after %s", p.name, failures)
            return replace(reply, provider=p.name, model=p.model, cost_inr=p.cost_inr(reply.usage))
        raise AllProvidersFailed(failures)

    def _call_with_retries(self, p: Provider, call: Call, shown: _Shown | None,
                           attempts: list[int]) -> LLMReply:
        for attempt in range(self.retry.attempts):
            try:
                return self._attempt(p, attempt, call, attempts)
            except ProviderError as e:
                last_try = attempt == self.retry.attempts - 1
                if not e.kind.retryable or last_try or (shown is not None and shown.any):
                    raise
                wait = self.retry.backoff(attempt, self.rand)
                if e.retry_after_s is not None:
                    if e.retry_after_s > self.retry.max_retry_after_s:
                        raise                      # "come back in 45 s": nobody waits that long; fall back
                    wait = max(wait, e.retry_after_s)
                log.info("provider %s: %s, retry %d in %.2f s", p.name, e.kind.value, attempt + 1, wait)
                self.sleep(wait)
        raise AssertionError("unreachable")        # the loop always returns or raises

    def _attempt(self, p: Provider, attempt: int, call: Call, attempts: list[int]) -> LLMReply:
        """One HTTP attempt, as a GenAI client span. Only ids, counts and error kinds: never message content."""
        attempts[0] += 1
        with TRACER.start_as_current_span(f"chat {p.model}", kind=SpanKind.CLIENT) as span:
            span.set_attribute(GEN_AI_OPERATION, "chat")
            span.set_attribute(GEN_AI_PROVIDER, p.name)
            span.set_attribute(GEN_AI_REQUEST_MODEL, p.model)
            span.set_attribute("llm.attempt", attempt + 1)
            try:
                reply = call(p.client)
            except ProviderError as e:
                span.set_attribute("error.type", e.kind.value)
                span.set_status(StatusCode.ERROR, e.kind.value)
                raise
            if reply.usage.input_tokens is not None:
                span.set_attribute(GEN_AI_INPUT_TOKENS, reply.usage.input_tokens)
            if reply.usage.output_tokens is not None:
                span.set_attribute(GEN_AI_OUTPUT_TOKENS, reply.usage.output_tokens)
            return reply


# ---------- configuration ----------

_VAR = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def expand(value: object, env: dict[str, str]) -> object:
    """'${NAME:-default}' → the environment variable, or the default. Lets the config file name secrets
    without containing them."""
    if not isinstance(value, str):
        return value
    return _VAR.sub(lambda m: env.get(m.group(1)) or (m.group(2) or ""), value)


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "gateway.toml"


def read_config(path: Path | str | None = None, env: dict[str, str] | None = None) -> dict:
    env = dict(os.environ) if env is None else env
    path = Path(path or env.get("AGENT_GATEWAY_CONFIG") or DEFAULT_CONFIG)
    return tomllib.loads(path.read_text(encoding="utf-8"))


def load_gateway(path: Path | str | None = None, env: dict[str, str] | None = None) -> FallbackChat:
    env = dict(os.environ) if env is None else env
    config = read_config(path, env)
    breaker_cfg = config.get("breaker", {})
    providers: list[Provider] = []
    for raw in config.get("providers", []):
        p = {k: expand(v, env) for k, v in raw.items()}
        if p.get("enabled_if_env") and not env.get(p["enabled_if_env"]):
            log.info("provider %s disabled: %s is not set", p["name"], p["enabled_if_env"])
            continue
        common = {"name": p["name"], "model": p["model"], "timeout_s": float(p.get("timeout_s", 60)),
                  "connect_timeout_s": float(p.get("connect_timeout_s", 2)),
                  "first_chunk_timeout_s": float(p.get("first_chunk_timeout_s", 60)),
                  "stall_timeout_s": float(p.get("stall_timeout_s", 10))}
        prices = {"price_in_inr_per_million": float(p.get("price_in_inr_per_million", 0)),
                  "price_out_inr_per_million": float(p.get("price_out_inr_per_million", 0))}
        if p["kind"] == "ollama":
            client: ChatModel = OllamaChat(p["base_url"], **common)
        elif p["kind"] == "openai_compatible":
            key = env.get(p["api_key_env"]) if p.get("api_key_env") else None
            client = OpenAICompatChat(p["base_url"], api_key=key, **common)
        else:
            raise ValueError(f"unknown provider kind {p['kind']!r}")
        providers.append(Provider(p["name"], client, p["model"],
                                  CircuitBreaker(int(breaker_cfg.get("failures", 3)),
                                                 float(breaker_cfg.get("open_for_s", 30))), **prices))
    retry = RetryPolicy(**{k: (int(v) if k == "attempts" else float(v))
                           for k, v in config.get("retry", {}).items()})
    return FallbackChat(providers, retry)


__all__ = [
    "AllProvidersFailed",
    "CircuitBreaker",
    "Failure",
    "FallbackChat",
    "Provider",
    "RetryPolicy",
    "load_gateway",
]
