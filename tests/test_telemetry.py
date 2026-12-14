"""Tracing and the per-request cost/latency record: spans, traceparent propagation, token usage, privacy."""

import json

import httpx
from opentelemetry import trace

from agent_gateway.agent import Agent
from agent_gateway.gateway import CircuitBreaker, FallbackChat, Provider, RetryPolicy
from agent_gateway.llm import OllamaChat
from agent_gateway.openai_compat import OpenAICompatChat
from agent_gateway.telemetry import export_enabled, pseudonym, run_observed, setup_tracing
from agent_gateway.tools import ToolRegistry, balance_tool
from tests.test_agent import ACCOUNT, fake_ledger

QUESTION = "What's my balance? My PIN is 4321"          # text that must never reach a span or a log line

TOOL_CALL = {"message": {"role": "assistant", "content": "",
                         "tool_calls": [{"function": {"name": "get_balance", "arguments": {}}}]},
             "prompt_eval_count": 812, "eval_count": 24}
ANSWER = {"message": {"role": "assistant", "content": "Your available balance is ₹4,874.50."},
          "prompt_eval_count": 901, "eval_count": 31}


def ollama(*responses, prices=(100.0, 400.0)):
    queue = list(responses)

    def handle(request):
        status, body = queue.pop(0)
        return httpx.Response(status, json=body)

    client = OllamaChat("http://ollama", "qwen3:4b", transport=httpx.MockTransport(handle), name="local")
    provider = Provider("local", client, "qwen3:4b", CircuitBreaker(3, 30), *prices)
    return FallbackChat([provider], RetryPolicy(attempts=3), sleep=lambda s: None, rand=lambda: 0.5)


def traceparent_parts(header):
    _version, trace_id, parent_id, flags = header.split("-")
    return trace_id, parent_id, flags


def hex_id(n, width):
    return format(n, f"0{width}x")


def test_ledger_calls_carry_traceparent_of_the_current_trace(spans):
    seen = []
    client = fake_ledger(seen=seen)
    with trace.get_tracer("test").start_as_current_span("root") as root:
        client.get_balance(ACCOUNT)
        root_trace = hex_id(root.get_span_context().trace_id, 32)
    trace_id, parent_id, flags = traceparent_parts(seen[0].headers["traceparent"])
    assert trace_id == root_trace
    assert int(flags, 16) & 0x01                # bit 0 = sampled (the SDK also sets 0x02, W3C level 2 "random")
    http_span = next(s for s in spans.get_finished_spans() if s.name == "GET")
    assert parent_id == hex_id(http_span.context.span_id, 16)       # the ledger's parent is our client span
    assert http_span.parent.span_id == root.get_span_context().span_id


def test_one_agent_request_is_one_trace_with_tokens_cost_and_no_content(spans):
    seen = []
    gw = ollama((200, TOOL_CALL), (200, ANSWER))
    agent = Agent(gw, ToolRegistry([balance_tool(fake_ledger(seen=seen), ACCOUNT)]))
    result, record = run_observed(agent, QUESTION, ACCOUNT, env={"AGENT_LOG_SALT": "s"})

    assert result.stopped_reason == "answered"
    assert record["input_tokens"] == 812 + 901 and record["output_tokens"] == 24 + 31
    assert record["cost_inr_est"] == round((1713 * 100 + 55 * 400) / 1e6, 6)
    assert record["model_calls"] == 2 and record["attempts"] == 2
    assert record["providers"] == ["local", "local"] and record["tool_calls"] == ["get_balance"]
    assert record["user"] == pseudonym(ACCOUNT, {"AGENT_LOG_SALT": "s"}) and ACCOUNT not in json.dumps(record)

    finished = spans.get_finished_spans()
    assert {s.context.trace_id for s in finished} == {int(record["trace_id"], 16)}   # all one trace
    names = [s.name for s in finished]
    assert names.count("llm.chat") == 2 and names.count("chat qwen3:4b") == 2
    assert "tool get_balance" in names and names[-1] == "agent.request"
    chat = next(s for s in finished if s.name == "chat qwen3:4b")
    assert chat.attributes["gen_ai.usage.input_tokens"] == 812
    assert chat.attributes["gen_ai.provider.name"] == "local"
    assert traceparent_parts(seen[0].headers["traceparent"])[0] == record["trace_id"]   # ledger joins it

    # privacy: neither the question nor the answer appears in any span attribute or in the log record
    everything = json.dumps(record) + json.dumps([dict(s.attributes) for s in finished], default=str)
    assert "PIN" not in everything and "4321" not in everything and "4,874.50" not in everything


def test_retries_are_visible_as_failed_attempt_spans_and_counted(spans):
    gw = ollama((503, {"error": "busy"}), (200, ANSWER))
    result, record = run_observed(Agent(gw, ToolRegistry([])), "hi", ACCOUNT)
    assert result.stopped_reason == "answered" and record["attempts"] == 2
    attempts = [s for s in spans.get_finished_spans() if s.name == "chat qwen3:4b"]
    assert [a.attributes.get("error.type") for a in attempts] == ["server_error", None]
    assert attempts[0].status.status_code == trace.StatusCode.ERROR
    assert attempts[1].attributes["llm.attempt"] == 2


def test_failed_request_marks_the_root_span_as_an_error(spans):
    gw = ollama((400, {"error": "bad role"}))
    _result, record = run_observed(Agent(gw, ToolRegistry([])), "hi", ACCOUNT)
    assert record["outcome"] == "llm_request_rejected" and record["model_calls"] == 0
    root = spans.get_finished_spans()[-1]
    assert root.name == "agent.request" and root.status.status_code == trace.StatusCode.ERROR


def test_openai_adapter_reports_usage():
    body = {"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 50, "completion_tokens": 7}}
    client = OpenAICompatChat("http://x/v1", "m", transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json=body)))
    usage = client.chat([{"role": "user", "content": "x"}], []).usage
    assert (usage.input_tokens, usage.output_tokens) == (50, 7)


def test_missing_usage_is_unknown_not_zero():
    client = OllamaChat("http://o", "m", transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"message": {"content": "hi"}})))
    assert client.chat([], []).usage.input_tokens is None


def test_export_is_opt_in():
    assert not export_enabled({}) and export_enabled({"TRACING_EXPORT": "true"})
    assert setup_tracing("x", env={}) is None             # no SDK installed: the API stays a no-op


def test_pseudonym_is_stable_salted_and_not_the_id():
    a = pseudonym("acc_1", {"AGENT_LOG_SALT": "one"})
    assert a == pseudonym("acc_1", {"AGENT_LOG_SALT": "one"})
    assert a != pseudonym("acc_1", {"AGENT_LOG_SALT": "two"}) and "acc_1" not in a
