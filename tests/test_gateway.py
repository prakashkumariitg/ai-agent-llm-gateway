"""The gateway: error classification, adapter translation, retries, fallback, circuit breaker, config.
No network: fake providers for the policy, httpx.MockTransport for the adapters."""

import json
import threading

import httpx
import pytest

from agent_gateway.agent import Agent
from agent_gateway.gateway import (
    AllProvidersFailed,
    CircuitBreaker,
    FallbackChat,
    Provider,
    RetryPolicy,
    load_gateway,
)
from agent_gateway.llm import Failure, LLMReply, OllamaChat, ProviderError, ToolCall
from agent_gateway.openai_compat import OpenAICompatChat, to_openai_messages
from agent_gateway.tools import ToolRegistry, balance_tool
from tests.test_agent import ACCOUNT, fake_ledger

MSGS = [{"role": "user", "content": "balance?"}]


class FakeProvider:
    """Plays a script of outcomes: an LLMReply to return, or a Failure (or ProviderError) to raise."""

    def __init__(self, name, *script):
        self.name = name
        self.script = list(script)
        self.calls = 0

    def chat(self, messages, tools):
        self.calls += 1
        outcome = self.script.pop(0) if len(self.script) > 1 else self.script[0]   # last one repeats
        if isinstance(outcome, Failure):
            raise ProviderError(self.name, outcome, "scripted")
        if isinstance(outcome, ProviderError):
            raise outcome
        return outcome


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def gateway(*fakes, clock=None, failures=3, attempts=3):
    sleeps = []
    providers = [Provider(f.name, f, f"{f.name}-model", CircuitBreaker(failures, 30, clock or Clock()))
                 for f in fakes]
    gw = FallbackChat(providers, RetryPolicy(attempts=attempts, base_s=0.5, cap_s=4, max_retry_after_s=5),
                      sleep=sleeps.append, rand=lambda: 0.5)
    return gw, sleeps


OK = LLMReply("hello")


# ---------- fallback policy ----------

def test_first_provider_down_second_answers_and_reply_says_who():
    local, cloud = FakeProvider("local", Failure.UNREACHABLE), FakeProvider("cloud", OK)
    gw, sleeps = gateway(local, cloud)
    reply = gw.chat(MSGS, [])
    assert reply.content == "hello"
    assert (reply.provider, reply.model) == ("cloud", "cloud-model")
    assert local.calls == 1 and sleeps == []          # unreachable: no retry, straight to the next provider


def test_healthy_first_provider_means_second_is_never_called():
    local, cloud = FakeProvider("local", OK), FakeProvider("cloud", OK)
    gw, _ = gateway(local, cloud)
    assert gw.chat(MSGS, []).provider == "local"
    assert cloud.calls == 0


def test_server_errors_are_retried_with_exponential_backoff_then_succeed():
    local = FakeProvider("local", Failure.SERVER_ERROR, Failure.SERVER_ERROR, OK)
    cloud = FakeProvider("cloud", OK)
    gw, sleeps = gateway(local, cloud)
    assert gw.chat(MSGS, []).provider == "local"
    assert local.calls == 3 and cloud.calls == 0
    assert sleeps == [0.375, 0.75]                    # 0.5 * 2**n * jitter(0.75 with rand=0.5)


def test_server_errors_on_every_attempt_fall_back_after_the_last_retry():
    local, cloud = FakeProvider("local", Failure.SERVER_ERROR), FakeProvider("cloud", OK)
    gw, sleeps = gateway(local, cloud)
    assert gw.chat(MSGS, []).provider == "cloud"
    assert local.calls == 3 and len(sleeps) == 2      # no pointless sleep after the final attempt


@pytest.mark.parametrize("kind", [Failure.UNREACHABLE, Failure.TIMEOUT, Failure.MISCONFIGURED,
                                  Failure.BAD_RESPONSE])
def test_failures_that_wont_fix_themselves_fall_back_without_retrying(kind):
    local, cloud = FakeProvider("local", kind), FakeProvider("cloud", OK)
    gw, sleeps = gateway(local, cloud)
    assert gw.chat(MSGS, []).provider == "cloud"
    assert local.calls == 1 and sleeps == []


def test_short_retry_after_is_obeyed():
    local = FakeProvider("local", ProviderError("local", Failure.RATE_LIMITED, "slow down", retry_after_s=2), OK)
    gw, sleeps = gateway(local, FakeProvider("cloud", OK))
    assert gw.chat(MSGS, []).provider == "local"
    assert sleeps == [2]                              # max(backoff 0.375, Retry-After 2)


def test_long_retry_after_falls_back_instead_of_waiting():
    local = FakeProvider("local", ProviderError("local", Failure.RATE_LIMITED, "quota", retry_after_s=45))
    gw, sleeps = gateway(local, FakeProvider("cloud", OK))
    assert gw.chat(MSGS, []).provider == "cloud"
    assert sleeps == [] and local.calls == 1


def test_bad_request_is_our_bug_so_it_surfaces_and_does_not_fall_back_or_count():
    local, cloud = FakeProvider("local", Failure.BAD_REQUEST), FakeProvider("cloud", OK)
    gw, _ = gateway(local, cloud, failures=1)
    with pytest.raises(ProviderError) as e:
        gw.chat(MSGS, [])
    assert e.value.kind is Failure.BAD_REQUEST
    assert cloud.calls == 0
    assert gw.providers[0].breaker.state == CircuitBreaker.CLOSED   # even with a threshold of 1


def test_all_providers_failing_names_each_reason():
    gw, _ = gateway(FakeProvider("local", Failure.UNREACHABLE), FakeProvider("cloud", Failure.MISCONFIGURED))
    with pytest.raises(AllProvidersFailed) as e:
        gw.chat(MSGS, [])
    assert e.value.failures == [("local", "unreachable"), ("cloud", "misconfigured")]


# ---------- circuit breaker ----------

def test_breaker_skips_a_dead_provider_then_one_trial_brings_it_back():
    clock = Clock()
    local, cloud = FakeProvider("local", Failure.TIMEOUT), FakeProvider("cloud", OK)
    gw, _ = gateway(local, cloud, clock=clock)
    for _ in range(3):
        gw.chat(MSGS, [])
    assert gw.providers[0].breaker.state == CircuitBreaker.OPEN
    for _ in range(5):                                # open: local is not even tried (no 120 s timeouts)
        assert gw.chat(MSGS, []).provider == "cloud"
    assert local.calls == 3

    local.script = [OK]                               # local recovers
    clock.now = 29
    assert gw.chat(MSGS, []).provider == "cloud"      # still cooling down
    clock.now = 30
    assert gw.chat(MSGS, []).provider == "local"      # the trial succeeds
    assert gw.providers[0].breaker.state == CircuitBreaker.CLOSED


def test_failed_trial_reopens_the_breaker():
    clock = Clock()
    breaker = CircuitBreaker(2, 30, clock)
    for _ in range(2):
        assert breaker.allow()
        breaker.on_failure()
    clock.now = 30
    assert breaker.allow()
    breaker.on_failure()
    assert breaker.state == CircuitBreaker.OPEN
    clock.now = 59
    assert not breaker.allow()


def test_bad_request_during_the_trial_frees_the_slot():
    clock = Clock()
    local = FakeProvider("local", Failure.TIMEOUT)
    gw, _ = gateway(local, FakeProvider("cloud", OK), clock=clock, failures=1)
    gw.chat(MSGS, [])
    clock.now = 30
    local.script = [Failure.BAD_REQUEST]
    with pytest.raises(ProviderError):
        gw.chat(MSGS, [])
    local.script = [OK]
    assert gw.chat(MSGS, []).provider == "local"      # not stuck in half-open


def test_only_one_trial_among_many_threads():
    clock = Clock()
    breaker = CircuitBreaker(1, 30, clock)
    breaker.allow()
    breaker.on_failure()
    clock.now = 30
    allowed, start = [], threading.Barrier(40)

    def worker():
        start.wait()
        if breaker.allow():
            allowed.append(1)

    threads = [threading.Thread(target=worker) for _ in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(allowed) == 1


# ---------- the agent across providers ----------

def test_agent_survives_a_provider_dying_mid_conversation():
    """Step 1 (tool call) answered by local; local dies; step 2 (final answer) answered by cloud, which receives
    the whole history including local's tool call and the tool result."""
    local = FakeProvider("local", LLMReply("", [ToolCall("get_balance", {})]), Failure.UNREACHABLE)
    seen = []

    class Cloud(FakeProvider):
        def chat(self, messages, tools):
            seen.append([m["role"] for m in messages])
            return super().chat(messages, tools)

    cloud = Cloud("cloud", LLMReply("Your available balance is ₹4,874.50."))
    gw, _ = gateway(local, cloud)
    tools = ToolRegistry([balance_tool(fake_ledger(), ACCOUNT)])
    result = Agent(gw, tools).run("What's my balance?")
    assert result.stopped_reason == "answered"
    assert result.providers == ["local", "cloud"]
    assert seen == [["system", "user", "assistant", "tool"]]


def test_agent_stops_cleanly_when_every_provider_is_down():
    gw, _ = gateway(FakeProvider("local", Failure.UNREACHABLE), FakeProvider("cloud", Failure.TIMEOUT))
    result = Agent(gw, ToolRegistry([balance_tool(fake_ledger(), ACCOUNT)])).run("balance?")
    assert result.stopped_reason == "llm_unavailable"
    assert "local=unreachable" in result.steps[-2].data


def test_agent_reports_a_rejected_request_as_a_bug_not_an_outage():
    gw, _ = gateway(FakeProvider("local", Failure.BAD_REQUEST))
    result = Agent(gw, ToolRegistry([balance_tool(fake_ledger(), ACCOUNT)])).run("balance?")
    assert result.stopped_reason == "llm_request_rejected"


# ---------- adapters: error classification over HTTP ----------

def ollama(handler):
    return OllamaChat("http://ollama", "m", transport=httpx.MockTransport(handler), name="local")


def raise_(exc):
    def handler(request):
        raise exc
    return handler


@pytest.mark.parametrize(("handler", "kind"), [
    (raise_(httpx.ConnectError("refused")), Failure.UNREACHABLE),
    (raise_(httpx.ConnectTimeout("slow connect")), Failure.UNREACHABLE),
    (raise_(httpx.ReadTimeout("slow answer")), Failure.TIMEOUT),
    (raise_(httpx.RemoteProtocolError("dropped")), Failure.UNREACHABLE),
    (lambda r: httpx.Response(503, text="overloaded"), Failure.SERVER_ERROR),
    (lambda r: httpx.Response(401, text="bad key"), Failure.MISCONFIGURED),
    (lambda r: httpx.Response(404, text="model 'm' not found"), Failure.MISCONFIGURED),
    (lambda r: httpx.Response(400, text="invalid role"), Failure.BAD_REQUEST),
    (lambda r: httpx.Response(200, text="<html>proxy error</html>"), Failure.BAD_RESPONSE),
    (lambda r: httpx.Response(200, json={"unexpected": True}), Failure.BAD_RESPONSE),
])
def test_every_http_failure_gets_a_kind(handler, kind):
    with pytest.raises(ProviderError) as e:
        ollama(handler).chat(MSGS, [])
    assert e.value.kind is kind
    assert e.value.provider == "local"


def test_429_carries_retry_after():
    with pytest.raises(ProviderError) as e:
        ollama(lambda r: httpx.Response(429, headers={"Retry-After": "7"})).chat(MSGS, [])
    assert (e.value.kind, e.value.retry_after_s) == (Failure.RATE_LIMITED, 7.0)


def test_connect_timeout_is_short_and_read_timeout_long():
    client = OllamaChat("http://ollama", "m")
    assert client._http.timeout.connect == 2.0
    assert client._http.timeout.read == 120.0


# ---------- OpenAI-compatible adapter: translation ----------

HISTORY = [
    {"role": "system", "content": "rules"},
    {"role": "user", "content": "balance?"},
    {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_balance", "arguments": {}}}]},
    {"role": "tool", "tool_name": "get_balance", "content": '{"available": "₹4,874.50"}'},
]


def test_history_gets_call_ids_string_arguments_and_linked_results():
    out = to_openai_messages(HISTORY)
    call = out[2]["tool_calls"][0]
    assert call == {"id": "call_2_0", "type": "function",
                    "function": {"name": "get_balance", "arguments": "{}"}}
    assert out[2]["content"] is None
    assert out[3] == {"role": "tool", "tool_call_id": "call_2_0", "content": '{"available": "₹4,874.50"}'}


def test_openai_adapter_request_and_reply():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {
            "content": None,
            "tool_calls": [{"id": "x", "type": "function",
                            "function": {"name": "list_transactions", "arguments": '{"limit": 3}'}}]}}]})

    client = OpenAICompatChat("https://api.example.com/v1", "big-model", api_key="secret",
                              transport=httpx.MockTransport(handler), name="cloud")
    tools = [{"type": "function", "function": {"name": "list_transactions", "parameters": {}}}]
    reply = client.chat(HISTORY, tools)
    assert seen["url"] == "https://api.example.com/v1/chat/completions"
    assert seen["auth"] == "Bearer secret"
    assert seen["body"]["model"] == "big-model" and seen["body"]["tools"] == tools
    assert reply.tool_calls == [ToolCall("list_transactions", {"limit": 3})]   # string → object
    assert reply.content == ""


def test_openai_adapter_classifies_errors_the_same_way():
    client = OpenAICompatChat("https://api.example.com/v1", "m",
                              transport=httpx.MockTransport(lambda r: httpx.Response(502)), name="cloud")
    with pytest.raises(ProviderError) as e:
        client.chat(MSGS, [])
    assert e.value.kind is Failure.SERVER_ERROR


# ---------- config ----------

def test_config_cloud_provider_is_opt_in():
    gw = load_gateway(env={})
    assert [p.name for p in gw.providers] == ["local"]
    assert gw.providers[0].model == "qwen3:4b"


def test_config_reads_env_and_never_needs_the_key_in_the_file(tmp_path):
    gw = load_gateway(env={"CLOUD_LLM_API_KEY": "k", "CLOUD_LLM_MODEL": "m2", "AGENT_MODEL": "qwen3:8b"})
    assert [(p.name, p.model) for p in gw.providers] == [("local", "qwen3:8b"), ("cloud", "m2")]
    assert gw.providers[1].client._http.headers["Authorization"] == "Bearer k"
    assert gw.retry.attempts == 3 and gw.retry.max_retry_after_s == 5


def test_unknown_provider_kind_is_rejected(tmp_path):
    cfg = tmp_path / "g.toml"
    cfg.write_text('[[providers]]\nname="x"\nkind="mystery"\nbase_url="http://x"\nmodel="m"\n')
    with pytest.raises(ValueError, match="mystery"):
        load_gateway(cfg, env={})
