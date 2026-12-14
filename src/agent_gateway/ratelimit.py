"""Per-user token-bucket rate limiting, checked BEFORE any model call.

Each user has a bucket of up to `capacity` tokens refilling at `refill_per_s`; a request takes `cost` tokens or is
refused with an exact retry-after. Bursts up to capacity are fine (people ask follow-ups in a row); the long-run
rate is capped. No timers: state is (tokens, last time), refilled lazily on each request.

Shared in Redis so every gateway process enforces ONE limit per user. The read-compute-write runs as a Lua script,
which Redis executes atomically: a plain GET → compute → SET from Python would let two processes both spend the
last token (the same lost update the ledger prevents with SELECT ... FOR UPDATE).

If Redis is down the limiter FAILS OPEN to a per-process in-memory bucket (same arithmetic): it protects capacity
and cost, not money, so a cache outage must not take the agent down; the local bucket still bounds each process.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

log = logging.getLogger("agent_gateway.ratelimit")


@dataclass(frozen=True)
class Decision:
    allowed: bool
    remaining: float                 # tokens left after this request
    retry_after_s: float             # 0 when allowed; else seconds until `cost` tokens are available
    limit: int                       # capacity, for RateLimit-Limit style headers

    @property
    def retry_after_header(self) -> int:
        """Whole seconds, rounded UP: rounding down would send the client back too early, to be refused again."""
        return math.ceil(self.retry_after_s)


# KEYS[1] = bucket key; ARGV = capacity, refill per second, now (s), cost.
# Returns {allowed (0/1), tokens left, retry after} with the floats as strings (Redis truncates Lua numbers to ints).
LUA_TOKEN_BUCKET = """
local capacity = tonumber(ARGV[1])
local rate     = tonumber(ARGV[2])
local now      = tonumber(ARGV[3])
local cost     = tonumber(ARGV[4])

local state  = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(state[1])
local ts     = tonumber(state[2])
if tokens == nil then                       -- new (or expired) bucket: full
  tokens = capacity
  ts = now
end

local elapsed = math.max(0, now - ts)       -- a clock that goes backwards must not mint tokens
tokens = math.min(capacity, tokens + elapsed * rate)

local allowed, retry_after = 0, 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  retry_after = (cost - tokens) / rate
end

redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(math.max(now, ts)))
-- an idle bucket is full again after capacity/rate seconds, the same as a new one: safe to forget
redis.call('PEXPIRE', KEYS[1], math.ceil(capacity / rate * 1000))
return {allowed, tostring(tokens), tostring(retry_after)}
"""


class LocalTokenBucket:
    """The same arithmetic in Python, per process. The fail-open fallback, and the reference the Lua script is
    checked against in the tests."""

    def __init__(self, capacity: int, refill_per_s: float) -> None:
        self.capacity = capacity
        self.refill_per_s = refill_per_s
        self._state: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        with self._lock:
            tokens, ts = self._state.get(key, (float(self.capacity), now))
            tokens = min(self.capacity, tokens + max(0.0, now - ts) * self.refill_per_s)
            if tokens >= cost:
                tokens -= cost
                decision = Decision(True, tokens, 0.0, self.capacity)
            else:
                decision = Decision(False, tokens, (cost - tokens) / self.refill_per_s, self.capacity)
            self._state[key] = (tokens, max(now, ts))
            return decision


class TokenBucketLimiter:
    def __init__(self, client: redis.Redis, capacity: int, refill_per_s: float, name: str = "agent",
                 clock: Callable[[], float] = time.time) -> None:
        if capacity < 1 or refill_per_s <= 0:
            raise ValueError("capacity must be >= 1 and refill_per_s > 0")
        self.capacity = capacity
        self.refill_per_s = refill_per_s
        self.name = name
        self.clock = clock
        self._redis = client
        self._script = client.register_script(LUA_TOKEN_BUCKET)    # EVALSHA, re-sends the script if unknown
        self._local = LocalTokenBucket(capacity, refill_per_s)
        self.fail_open_count = 0

    def key(self, user_id: str) -> str:
        return f"rl:{self.name}:{user_id}"

    def acquire(self, user_id: str, cost: float = 1, now: float | None = None) -> Decision:
        """user_id must come from authentication, never from anything the client can choose."""
        if cost > self.capacity:
            raise ValueError(f"cost {cost} exceeds capacity {self.capacity}: it could never be allowed")
        now = self.clock() if now is None else now
        try:
            allowed, tokens, retry = self._script(keys=[self.key(user_id)],
                                                  args=[self.capacity, self.refill_per_s, repr(now), cost])
        except redis.RedisError as e:
            self.fail_open_count += 1
            log.warning("rate limiter: Redis unavailable (%s); using the local per-process bucket",
                        type(e).__name__)
            return self._local.acquire(self.key(user_id), now, cost)
        return Decision(bool(allowed), float(tokens), float(retry), self.capacity)


class RateLimitedAgent:
    """Runs the limit check before the agent, so a refused request costs one Redis round trip, not GPU seconds.
    Charged on admission: a request that later fails on our side still used its token (simple; a refund on
    server-side failure would be fairer)."""

    def __init__(self, agent, limiter: TokenBucketLimiter, user_id: str) -> None:
        self.agent = agent
        self.limiter = limiter
        self.user_id = user_id                       # from authentication (the signed-in account)
        self.last_decision: Decision | None = None

    def run(self, question: str):
        from agent_gateway.agent import AgentResult, Step
        from agent_gateway.telemetry import TRACER

        with TRACER.start_as_current_span("ratelimit.check") as span:
            decision = self.limiter.acquire(self.user_id)
            span.set_attribute("ratelimit.allowed", decision.allowed)
            span.set_attribute("ratelimit.remaining", round(decision.remaining, 3))
            span.set_attribute("ratelimit.local_fallback", self.limiter.fail_open_count > 0)
        self.last_decision = decision
        if not decision.allowed:
            wait = decision.retry_after_header
            answer = (f"You're sending requests too quickly. Please try again in {wait} second"
                      f"{'' if wait == 1 else 's'}.")
            return AgentResult(answer, "rate_limited", [Step("stopped", "rate_limited", answer)])
        return self.agent.run(question)


def fast_fail_client(url: str, timeout_s: float = 0.05) -> redis.Redis:
    """A Redis client that gives up fast: the limiter has a fallback, so one quick attempt is right. Retries are
    switched off EXPLICITLY because redis-py's default differs by constructor: built as Redis(host=..., port=...)
    it retried connection errors with backoff (measured 4.7-5.4 s per call with Redis down); from_url didn't.
    Explicit, so a refactor or library upgrade can't silently add seconds to every request in an outage."""
    return redis.Redis.from_url(url, socket_connect_timeout=timeout_s, socket_timeout=timeout_s,
                                retry=Retry(NoBackoff(), 0))


def load_limiter(config: dict, env: dict[str, str]) -> TokenBucketLimiter:
    """From gateway.toml's [rate_limit] table. Short Redis timeouts: if Redis is down we fall back to the local
    bucket within ~50 ms instead of stalling every request."""
    from agent_gateway.gateway import expand

    cfg = config.get("rate_limit", {})
    url = str(expand(cfg.get("redis_url", "redis://localhost:6379/1"), env))
    return TokenBucketLimiter(fast_fail_client(url), int(cfg.get("capacity", 5)),
                              float(cfg.get("refill_per_minute", 10)) / 60.0)
