"""Token-bucket rate limiter against real Redis (database 13, keys under a per-test prefix). Time is passed in, so
"wait 6 seconds" is now + 6: no sleeps. Skipped without Redis unless REQUIRE_REDIS=1 (set in CI)."""

import os
import random
import threading
import time
import uuid

import pytest
import redis

from agent_gateway.ratelimit import (
    Decision,
    LocalTokenBucket,
    RateLimitedAgent,
    TokenBucketLimiter,
    fast_fail_client,
    load_limiter,
)

URL = os.getenv("AGENT_TEST_REDIS_URL", "redis://localhost:6379/13")
RATE = 10 / 60                    # 10 per minute = one token every 6 s
T0 = 1_800_000_000.0


@pytest.fixture
def client():
    c = redis.Redis.from_url(URL, socket_connect_timeout=0.5)
    try:
        c.ping()
    except redis.RedisError:
        if os.getenv("REQUIRE_REDIS") == "1":
            pytest.fail(f"Redis required but not reachable at {URL}")
        pytest.skip("Redis not running (docker compose up -d in 0-dev-platform)")
    yield c
    c.close()


@pytest.fixture
def limiter(client):
    lim = TokenBucketLimiter(client, capacity=5, refill_per_s=RATE, name=f"test-{uuid.uuid4().hex[:8]}")
    yield lim
    for key in client.scan_iter(f"rl:{lim.name}:*"):
        client.delete(key)


class LocalLimiter:
    """The in-memory bucket with the limiter's interface, so the same tests run on both."""

    def __init__(self):
        self.bucket = LocalTokenBucket(5, RATE)

    def acquire(self, user_id, cost=1, now=None):
        return self.bucket.acquire(user_id, now, cost)


@pytest.fixture(params=["redis", "local"])
def any_limiter(request):
    if request.param == "local":
        return LocalLimiter()
    return request.getfixturevalue("limiter")


def allowed(lim, n, user="u1", now=T0):
    return [lim.acquire(user, now=now).allowed for _ in range(n)]


# ---------- the algorithm (Redis and local must agree) ----------

def test_burst_up_to_capacity_then_refused_with_exact_retry_after(any_limiter):
    assert allowed(any_limiter, 5) == [True] * 5
    d = any_limiter.acquire("u1", now=T0)
    assert not d.allowed
    assert d.retry_after_s == pytest.approx(6.0)     # 1 token at 1 per 6 s
    assert d.retry_after_header == 6


def test_idle_hour_banks_only_capacity(any_limiter):
    any_limiter.acquire("u1", now=T0)
    later = T0 + 3600
    assert allowed(any_limiter, 8, now=later) == [True] * 5 + [False] * 3


def test_refills_one_token_every_six_seconds(any_limiter):
    allowed(any_limiter, 5)
    assert not any_limiter.acquire("u1", now=T0 + 5.9).allowed
    d = any_limiter.acquire("u1", now=T0 + 12)       # 2 tokens back by now (the refusal at 5.9 cost nothing)
    assert d.allowed and d.remaining == pytest.approx(1.0)


def test_retry_after_rounds_up_partial_seconds(any_limiter):
    allowed(any_limiter, 5)
    d = any_limiter.acquire("u1", now=T0 + 0.6)      # 0.1 token refilled: 5.4 s to go
    assert d.retry_after_s == pytest.approx(5.4)
    assert d.retry_after_header == 6                 # never send the client back too early


def test_users_have_separate_buckets(any_limiter):
    allowed(any_limiter, 5, user="asha")
    assert not any_limiter.acquire("asha", now=T0).allowed
    assert any_limiter.acquire("ravi", now=T0).allowed


def test_cost_above_one(any_limiter):
    assert any_limiter.acquire("u1", cost=3, now=T0).allowed
    d = any_limiter.acquire("u1", cost=3, now=T0)    # 2 left, needs 3
    assert not d.allowed and d.retry_after_s == pytest.approx(6.0)


def test_clock_going_backwards_mints_no_tokens(any_limiter):
    allowed(any_limiter, 5, now=T0)
    assert not any_limiter.acquire("u1", now=T0 - 600).allowed
    assert not any_limiter.acquire("u1", now=T0 + 1).allowed     # and the stored time didn't move back


def test_redis_lua_matches_the_python_reference_on_random_traffic(limiter):
    rng = random.Random(7)
    local = LocalTokenBucket(5, RATE)
    now = T0
    for _ in range(500):
        now += rng.choice([0, 0, 0.5, 2, 6, 15, 40])
        user = rng.choice(["a", "b", "c"])
        cost = rng.choice([1, 1, 1, 2])
        r, py = limiter.acquire(user, cost=cost, now=now), local.acquire(user, now, cost)
        assert r.allowed == py.allowed
        assert r.remaining == pytest.approx(py.remaining)
        assert r.retry_after_s == pytest.approx(py.retry_after_s)


# ---------- Redis specifics ----------

def test_fifty_simultaneous_requests_on_five_tokens_allow_exactly_five(limiter):
    barrier = threading.Barrier(50)
    results = []

    def worker():
        barrier.wait()
        results.append(limiter.acquire("burst", now=T0).allowed)

    threads = [threading.Thread(target=worker) for _ in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(True) == 5


def test_without_the_atomic_script_the_same_burst_overspends(client):
    """Why Lua: a plain read in Python, decide, write back. Every thread reads before anyone writes (the barrier
    forces the worst interleaving), so all 50 see 5 tokens and all are allowed."""
    key = f"rl:naive-{uuid.uuid4().hex[:8]}"
    barrier = threading.Barrier(50)
    results = []

    def naive():
        tokens = float(client.hget(key, "tokens") or 5)
        barrier.wait()
        if tokens >= 1:
            client.hset(key, "tokens", tokens - 1)
            results.append(True)

    threads = [threading.Thread(target=naive) for _ in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    client.delete(key)
    assert len(results) == 50                        # 10x the limit: the lost update


def test_idle_buckets_expire_after_a_full_refill_time(limiter, client):
    limiter.acquire("u1", now=T0)
    ttl_ms = client.pttl(limiter.key("u1"))
    assert 29_000 < ttl_ms <= 30_000                 # capacity 5 / (1 per 6 s) = 30 s


def test_cost_above_capacity_is_a_config_error(limiter):
    with pytest.raises(ValueError, match="capacity"):
        limiter.acquire("u1", cost=6, now=T0)


def test_redis_down_fails_open_fast_to_a_local_bucket_that_still_limits():
    lim = TokenBucketLimiter(fast_fail_client("redis://127.0.0.1:1/0"), capacity=5, refill_per_s=RATE)
    started = time.perf_counter()
    assert allowed(lim, 6) == [True] * 5 + [False]   # not "allow everything": bounded per process
    assert lim.fail_open_count == 6
    # A client built as Redis(host=, port=) with default retries made this take ~25 s. An outage must not stall.
    assert time.perf_counter() - started < 2


# ---------- in front of the agent ----------

class NeverCalledAgent:
    def __init__(self):
        self.runs = 0

    def run(self, question):
        self.runs += 1
        from agent_gateway.agent import AgentResult
        return AgentResult("ok", "answered")


def test_refused_request_never_reaches_the_agent(limiter):
    limiter.clock = lambda: T0
    inner = NeverCalledAgent()
    agent = RateLimitedAgent(inner, limiter, "acc_asha")
    results = [agent.run("balance?") for _ in range(6)]
    assert [r.stopped_reason for r in results] == ["answered"] * 5 + ["rate_limited"]
    assert inner.runs == 5                           # the 6th cost one Redis call, no model call
    assert "try again in 6 seconds" in results[-1].answer


def test_limiter_settings_come_from_gateway_toml():
    from agent_gateway.gateway import read_config
    lim = load_limiter(read_config(env={}), env={})
    assert lim.capacity == 5 and lim.refill_per_s == pytest.approx(RATE)


def test_decision_header_for_whole_and_tiny_waits():
    assert Decision(False, 0, 6.0, 5).retry_after_header == 6
    assert Decision(False, 0.99, 0.06, 5).retry_after_header == 1
