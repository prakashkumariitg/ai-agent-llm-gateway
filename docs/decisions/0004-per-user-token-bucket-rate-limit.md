# 4. Per-user rate limit: token bucket in Redis, Lua for atomicity, fail open

Date: 25 Dec 2026 · Status: accepted

## Context

Each agent question costs GPU seconds (local) or money and shared quota (cloud). One user, script or attacker
looping requests can starve everyone else or run up a bill. Several gateway processes may run at once.

## Decision

- **Token bucket** per authenticated account: capacity 5 (bursts of follow-up questions are normal), refill
  10/min (caps the average). Chosen over a fixed window (boundary bursts: 2x the limit in 2 s) and a sliding
  log (memory grows with the limit). Lazy refill: store `{tokens, ts}`, no timers.
- **One question = 1 token**, charged when admitted, **checked before the agent runs**. Per-LLM-token budgets
  (two buckets, like providers' RPM + TPM) need the cost logging coming next.
- **Shared in Redis; the read-compute-write is a Lua script**, which Redis runs atomically. GET → Python →
  SET loses updates under concurrency (proved: 50 of 50 allowed on 5 tokens) exactly like the ledger's balances
  without `FOR UPDATE`; MULTI/EXEC can't branch on a value read inside it. With the script: exactly 5 of 50.
- **Time is passed in** (tests inject it; elapsed clamped at 0 so a clock going backwards mints nothing). At
  multi-machine scale: Redis `TIME` inside the script, one clock for all.
- **Idle keys expire** after `capacity / rate`: a bucket idle that long is full, identical to a new one.
- **Redis down → fail open to a per-process bucket** with the same arithmetic, logged and counted. The limiter
  protects capacity and cost, not money: an outage of the limiter must not become an outage of the agent, but
  the local bucket keeps each process bounded (roughly N x the limit for N processes).
- **Retries explicitly off, short timeouts (50 ms).** Found while testing: redis-py's default retry differs by
  constructor (a client built as `Redis(host=, port=)` retried with backoff, ~5 s per call with Redis down;
  `from_url` didn't). Explicit so a refactor can't silently stall every request in an outage. (The risk service
  got the same explicit setting and a timing guard on its Redis-down test.)
- Keyed by the authenticated account id, never a client-controlled header or IP.

## Consequences

- A refused request costs ~1 ms; the agent and model never see it. The CLI shows tokens left.
- Requests that fail on our side still cost a token (refund on server error would be fairer).
- During a Redis outage the limit is per process, not global; and every request still pays one failed
  connect (~50 ms). A small breaker in front of Redis would skip even that.
