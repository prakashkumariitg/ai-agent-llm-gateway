# 3. LLM gateway: provider adapters, retries, fallback and a breaker per provider

Date: 24 Dec 2026 · Status: accepted

## Context

The agent called one local model directly. If Ollama was stopped, slow or loading, the agent stopped
(`llm_unavailable`). A second provider should take over automatically, without the agent loop knowing.

## Decision

- **Adapters behind one protocol.** `ChatModel.chat(messages, tools) -> LLMReply`. One adapter per API shape:
  Ollama native, and OpenAI-compatible (covers most cloud providers and Ollama's `/v1`). Our history stays
  Ollama-shaped; the OpenAI adapter adds call ids, turns arguments into JSON strings, links tool results with
  `tool_call_id`, and parses string arguments in replies back into objects. Quirks stay inside adapters.
- **Classify every failure once** (`post_json`, shared by all adapters) into a kind; the gateway's policy is a
  function of the kind (README table). A 4xx other than 401/403/404/408/429 means our request is malformed:
  it's raised, not hidden behind a fallback, and doesn't count against the provider.
- **Retries only for brief failures** (5xx, 429 with a short `Retry-After`): exponential backoff with jitter,
  3 attempts per provider. Safe because a chat completion has no side effects (the agent executes tools; ledger
  POSTs carry idempotency keys). The price of a retry is tokens and latency, not correctness.
- **Short connect timeout (2 s), long read timeout** (120 s local, 30 s cloud): a stopped provider is detected
  in milliseconds to 2 s, while slow generation is still allowed.
- **Circuit breaker per provider** (port of the ledger's): 3 failures → skipped 30 s → one trial.
- **Order and providers in `gateway.toml`**, with `${ENV:-default}` expansion; secrets only by env var name.
  Local first (privacy); the cloud provider is **opt-in** (`enabled_if_env`).
- **Record the provider on every reply** for debugging, audit (whose data went where) and cost.
- TOML (stdlib `tomllib`) rather than YAML: no new runtime dependency.

## Consequences

- Turning off provider 1 sends traffic to provider 2 automatically (demonstrated; tests cover each failure kind).
- The fallback model may behave differently: run the evals per provider (`AGENT_GATEWAY_CONFIG`). Through the
  OpenAI-compatible endpoint the same Qwen3 4B passed 13/13 but was much slower (349 s vs native); likely because
  the native `think: false` flag isn't sent there. Not yet investigated.
- No real cloud provider tested yet (no API key); the adapter is proven against an OpenAI-compatible server.
- Retries spend tokens; cost logging (26 Dec) will make that visible. Rate limiting per user comes next (25 Dec).
