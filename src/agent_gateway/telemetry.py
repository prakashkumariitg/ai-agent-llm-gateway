"""Tracing (OpenTelemetry) and one cost/latency log line per agent request.

- Spans: agent.request → ratelimit.check, llm.chat → "chat {model}" per attempt (GenAI conventions) → HTTP,
  tool {name} → HTTP → (ledger's own spans, joined via the W3C traceparent header).
- Export only when TRACING_EXPORT=true (OTLP over HTTP to OTEL_EXPORTER_OTLP_ENDPOINT, default
  http://localhost:4318: Jaeger in 0-dev-platform). Otherwise the OTel API is a no-op: no cost, no headers.
- Privacy: no question, answer or tool result ever goes into a span or a log line. Ids, counts, timings,
  outcomes only; the user is a salted hash, not the account id.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections.abc import Mapping

import httpx
from opentelemetry import trace
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter

TRACER = trace.get_tracer("agent_gateway")
request_log = logging.getLogger("agent_gateway.requests")

# OpenTelemetry GenAI semantic conventions (still "in development"; gen_ai.system was renamed
# gen_ai.provider.name recently, so the names are written out here, checked against semconv 0.67b1).
GEN_AI_OPERATION = "gen_ai.operation.name"
GEN_AI_PROVIDER = "gen_ai.provider.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"


def export_enabled(env: Mapping[str, str]) -> bool:
    return env.get("TRACING_EXPORT", "").strip().lower() in ("1", "true", "yes")


def setup_tracing(service_name: str = "agent-gateway", exporter: SpanExporter | None = None,
                  env: Mapping[str, str] | None = None) -> TracerProvider | None:
    """Install the SDK. With an exporter given (tests) spans go there synchronously; otherwise only when
    TRACING_EXPORT is on, through a BATCH processor: spans are queued and sent in the background, so a request
    never waits for telemetry, and if Jaeger is down spans are dropped (bounded queue), never the request."""
    env = os.environ if env is None else env
    if exporter is not None:
        processor = SimpleSpanProcessor(exporter)
    elif export_enabled(env):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        base = env.get("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318").rstrip("/")
        processor = BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{base}/v1/traces", timeout=2))
    else:
        return None
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(processor)
    trace.set_tracer_provider(provider)
    return provider


def instrument_http(client: httpx.Client) -> httpx.Client:
    """HTTP client spans + traceparent injection for THIS client. Per client, not the global instrument(): the
    global one only wraps httpx's real network transport, so it silently skipped our MockTransport tests."""
    HTTPXClientInstrumentor.instrument_client(client)
    return client


def pseudonym(user_id: str, env: Mapping[str, str] | None = None) -> str:
    """Stable per user, not reversible without the salt; rotate the salt and old logs can't be linked."""
    env = os.environ if env is None else env
    salt = env.get("AGENT_LOG_SALT", "dev-only-salt")       # a real deployment keeps this as a secret
    return "u_" + hashlib.sha256(f"{salt}:{user_id}".encode()).hexdigest()[:12]


def current_trace_id() -> str | None:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None


def request_record(result, trace_id: str | None, user: str, latency_ms: float) -> dict:
    calls = result.llm_calls
    return {
        "event": "agent.request",
        "trace_id": trace_id,
        "user": user,
        "outcome": result.stopped_reason,
        "latency_ms": round(latency_ms, 1),
        "model_calls": len(calls),
        "attempts": sum(c["attempts"] for c in calls),       # includes retries and fallbacks
        "providers": [c["provider"] for c in calls],
        "input_tokens": sum(c["input_tokens"] or 0 for c in calls),
        "output_tokens": sum(c["output_tokens"] or 0 for c in calls),
        "cost_inr_est": round(sum(c["cost_inr"] for c in calls), 6),
        "llm_ms": round(sum(c["latency_ms"] for c in calls), 1),
        # streamed answers: from the start of the final model call to its first visible text
        "answer_first_token_ms": (round(calls[-1]["first_token_ms"], 1)
                                  if calls and calls[-1].get("first_token_ms") is not None else None),
        "tool_calls": [s.name for s in result.steps if s.kind == "tool_call"],
    }


def run_observed(agent, question: str, user_id: str, env: Mapping[str, str] | None = None):
    """Root span for one agent request, then one JSON log line. Returns (result, record)."""
    user = pseudonym(user_id, env)
    started = time.perf_counter()
    with TRACER.start_as_current_span("agent.request") as span:
        span.set_attribute("enduser.pseudo.id", user)
        result = agent.run(question)
        span.set_attribute("agent.outcome", result.stopped_reason)
        if result.stopped_reason not in ("answered", "rate_limited", "cache_hit"):
            span.set_status(trace.StatusCode.ERROR, result.stopped_reason)
        trace_id = current_trace_id()
    record = request_record(result, trace_id, user, (time.perf_counter() - started) * 1000)
    request_log.info(json.dumps(record))
    return result, record
