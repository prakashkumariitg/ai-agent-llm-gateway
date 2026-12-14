# 5. OpenTelemetry tracing and one cost/latency log line per request

Date: 26 Dec 2026 · Status: accepted

## Context

A question touches the rate limiter, the model (several calls, maybe retries and a fallback provider) and the
ledger (a separate Java service). Logs per service can't show where one request's time and money went.

## Decision

- **OpenTelemetry** (vendor-neutral), OTLP/HTTP to **Jaeger** in the platform stack. Spans: `agent.request` →
  `ratelimit.check`, `llm.chat` → `chat {model}` per HTTP attempt, `tool {name}` → HTTP client span.
- **Propagation:** W3C `traceparent` on every ledger and provider request, so the ledger's spans join the trace.
  Each httpx client is instrumented explicitly (`instrument_client`): the global `instrument()` only wraps
  httpx's real network transport, so it silently skipped `MockTransport` and the tests would have proved nothing.
- **GenAI semantic conventions** for model spans (`gen_ai.provider.name`, `gen_ai.request.model`,
  `gen_ai.usage.input_tokens/output_tokens`), checked against semconv 0.67b1: `gen_ai.system` was recently
  deprecated in favour of `gen_ai.provider.name`. Written as strings (the constants are in a private module).
- **Cost:** tokens as reported by the provider × per-provider prices in `gateway.toml` (with the date checked);
  summed over every attempt. An estimate for trends and budgets; the invoice is the truth. Failed attempts
  usually report no usage: they're counted as attempts and timed.
- **One JSON log line per request** with the trace id (log → trace), pseudonymous user (salted SHA-256),
  outcome, latency, model calls, attempts, providers, tokens, cost, tool names.
- **Privacy:** no prompt, answer or tool result in spans or logs, enforced by a test.
- **Export opt-in** (`TRACING_EXPORT=true`); batch processor (requests never wait; spans dropped if Jaeger is
  down); the CLI flushes on exit. Sampling: all (dev).

## Consequences

- One trace answers "where did the time go": model ~99%, ledger ~0.1%.
- The token counts exposed hidden reasoning cost (510 output tokens for a short answer).
- The agent's traces never reach the risk service, by design: the agent can't move money. A trace that did
  would be a security finding.
- At scale: metrics (histograms) for p50/p99 and cost per user, tail-based sampling in a collector.
