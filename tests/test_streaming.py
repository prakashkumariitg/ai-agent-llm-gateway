"""Streaming: both wire formats, the reasoning filter, the two timeouts, and the gateway's rule that retries and
fallback stop once any text has reached the user. No model needed: MockTransport, a tiny real socket server,
and scripted fake providers."""

import json
import socket
import threading
import time

import httpx
import pytest

from agent_gateway.agent import Agent
from agent_gateway.gateway import CircuitBreaker, FallbackChat, Provider, RetryPolicy
from agent_gateway.llm import (
    Failure,
    LLMReply,
    OllamaChat,
    ProviderError,
    StreamCutOff,
    ThinkFilter,
    ToolCall,
    Usage,
)
from agent_gateway.openai_compat import OpenAICompatChat
from agent_gateway.tools import ToolRegistry, balance_tool
from tests.test_agent import ACCOUNT, fake_ledger

MSGS = [{"role": "user", "content": "balance?"}]
TOOLS = [{"type": "function", "function": {"name": "get_balance"}}]


def streamed(lines, status=200, delays=None):
    """A MockTransport answering with these lines (bytes, one per chunk), optionally sleeping before each."""
    sent = []

    def body():
        for i, line in enumerate(lines):
            if delays and delays[i]:
                time.sleep(delays[i])
            yield (line + "\n").encode()

    def handle(request):
        sent.append(json.loads(request.content))
        return httpx.Response(status, content=body())
    return httpx.MockTransport(handle), sent


def ndjson(*objs):
    return [json.dumps(o) for o in objs]


def collect():
    pieces = []
    return pieces, pieces.append


# ---------------------------------------------------------------- the reasoning filter

@pytest.mark.parametrize("pieces, shown", [
    (["Your bal", "ance is ₹10."], "Your balance is ₹10."),                     # plain text passes at once
    (["\n\n", "Hello"], "Hello"),                                               # leading whitespace dropped
    (["<thi", "nk>let me see", " more</th", "ink>\n\n", "Hello"], "Hello"),   # block split across pieces
    (["reasoning without an opening tag</think>", "\n\nHi"], "Hi"),            # what qwen3:4b writes
    (["<", "b>bold</b>"], "<b>bold</b>"),                                      # "<" alone could be "<think>"
])
def test_think_filter_shows_only_the_answer(pieces, shown):
    f = ThinkFilter()
    assert "".join(f.feed(p) for p in pieces) == shown


def test_think_filter_holds_text_while_it_could_still_be_a_think_block():
    f = ThinkFilter()
    assert f.feed("<thin") == ""
    assert f.feed("k>secret") == ""
    assert f.feed(" stuff") == ""


# ---------------------------------------------------------------- Ollama NDJSON

def test_ollama_streams_answer_text_and_never_the_separate_reasoning():
    transport, sent = streamed(ndjson(
        {"message": {"role": "assistant", "content": "", "thinking": "The user wants"}, "done": False},
        {"message": {"role": "assistant", "content": "", "thinking": " their balance."}, "done": False},
        {"message": {"role": "assistant", "content": "Your balance"}, "done": False},
        {"message": {"role": "assistant", "content": " is ₹10."}, "done": False},
        {"message": {"role": "assistant", "content": ""}, "done": True, "prompt_eval_count": 100, "eval_count": 9}))
    pieces, sink = collect()

    reply = OllamaChat("http://ollama", "qwen3:4b", transport=transport).chat_stream(MSGS, TOOLS, sink)

    assert pieces == ["Your balance", " is ₹10."]
    assert reply.content == "Your balance is ₹10."
    assert reply.usage == Usage(100, 9)
    assert sent[0]["stream"] is True and sent[0]["think"] is True


def test_ollama_stream_with_reasoning_mixed_into_content_shows_only_what_follows_it():
    transport, _ = streamed(ndjson(
        {"message": {"content": "Okay, the user"}, "done": False},
        {"message": {"content": " asks.</think>"}, "done": False},
        {"message": {"content": "\n\nHello"}, "done": False},
        {"message": {"content": ""}, "done": True}))
    pieces, sink = collect()
    reply = OllamaChat("http://ollama", "m", transport=transport).chat_stream(MSGS, TOOLS, sink)
    # "Okay, the user" doesn't start with a tag, so a stream can't know it is reasoning: it IS shown. That is why
    # the adapter asks Ollama to separate reasoning (think=True). The final reply text is still cleaned.
    assert pieces[0] == "Okay, the user"
    assert reply.content == "Hello"


def test_ollama_stream_tool_call_and_no_visible_text():
    transport, _ = streamed(ndjson(
        {"message": {"content": "", "thinking": "need a tool"}, "done": False},
        {"message": {"content": "", "tool_calls": [{"function": {"name": "get_balance", "arguments": {}}}]},
         "done": False},
        {"message": {"content": ""}, "done": True, "prompt_eval_count": 5, "eval_count": 2}))
    pieces, sink = collect()
    reply = OllamaChat("http://ollama", "m", transport=transport).chat_stream(MSGS, TOOLS, sink)
    assert pieces == []
    assert reply.tool_calls == [ToolCall("get_balance", {})]


@pytest.mark.parametrize("lines, status, kind", [
    (ndjson({"message": {"content": "Hel"}, "done": False}), 200, Failure.BAD_RESPONSE),   # ended without done
    (ndjson({"message": {"content": "Hel"}, "done": False}, {"error": "model crashed"}), 200, Failure.SERVER_ERROR),
    (["not json"], 200, Failure.BAD_RESPONSE),
    (['{"error": "model not found"}'], 404, Failure.MISCONFIGURED),                         # before streaming
    (['{"error": "overloaded"}'], 503, Failure.SERVER_ERROR),
])
def test_ollama_stream_failures_are_classified_like_ordinary_calls(lines, status, kind):
    transport, _ = streamed(lines, status=status)
    with pytest.raises(ProviderError) as e:
        OllamaChat("http://ollama", "m", transport=transport).chat_stream(MSGS, TOOLS, lambda p: None)
    assert e.value.kind is kind


# ---------------------------------------------------------------- OpenAI-compatible SSE

def sse(*chunks):
    return [": keep-alive"] + [f"data: {json.dumps(c)}" for c in chunks] + ["data: [DONE]"]


def test_openai_stream_joins_tool_call_fragments_per_index_and_parses_them_at_the_end():
    transport, sent = streamed(sse(
        {"choices": [{"delta": {"role": "assistant", "content": "", "reasoning": "hmm"}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "c1", "function": {"name": "explain_transaction", "arguments": '{"transf'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 1, "id": "c2", "function": {"name": "get_balance", "arguments": ""}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'er_id": "trf_1'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"}'}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 7}}))
    pieces, sink = collect()

    reply = OpenAICompatChat("http://cloud/v1", "m", transport=transport).chat_stream(MSGS, TOOLS, sink)

    assert pieces == []                                      # reasoning is never forwarded
    assert reply.tool_calls == [ToolCall("explain_transaction", {"transfer_id": "trf_1"}),
                                ToolCall("get_balance", {})]
    assert reply.usage == Usage(50, 7)
    assert sent[0]["stream"] is True and sent[0]["stream_options"] == {"include_usage": True}


def test_openai_stream_text():
    transport, _ = streamed(sse({"choices": [{"delta": {"content": "Your balance"}}]},
                                {"choices": [{"delta": {"content": " is ₹10."}, "finish_reason": "stop"}]}))
    pieces, sink = collect()
    reply = OpenAICompatChat("http://cloud/v1", "m", transport=transport).chat_stream(MSGS, TOOLS, sink)
    assert pieces == ["Your balance", " is ₹10."] and reply.content == "Your balance is ₹10."


def test_openai_stream_that_ends_early_is_a_bad_response_not_a_short_answer():
    transport, _ = streamed([f"data: {json.dumps({'choices': [{'delta': {'content': 'Your bal'}}]})}"])
    with pytest.raises(ProviderError) as e:
        OpenAICompatChat("http://cloud/v1", "m", transport=transport).chat_stream(MSGS, TOOLS, lambda p: None)
    assert e.value.kind is Failure.BAD_RESPONSE


# ---------------------------------------------------------------- the two timeouts

def ollama(transport, first=0.5, stall=0.2):
    return OllamaChat("http://ollama", "m", transport=transport, first_chunk_timeout_s=first, stall_timeout_s=stall)


def test_slow_first_chunk_is_allowed_up_to_its_own_longer_limit():
    lines = ndjson({"message": {"content": "Hi"}, "done": False}, {"message": {"content": ""}, "done": True})
    transport, _ = streamed(lines, delays=[0.35, 0.05])          # longer than the stall limit, shorter than first
    assert ollama(transport).chat_stream(MSGS, TOOLS, lambda p: None).content == "Hi"


def test_no_first_chunk_in_time_is_a_timeout():
    transport, _ = streamed(ndjson({"message": {"content": "Hi"}, "done": True}), delays=[0.8])
    with pytest.raises(ProviderError) as e:
        ollama(transport).chat_stream(MSGS, TOOLS, lambda p: None)
    assert e.value.kind is Failure.TIMEOUT and "first chunk" in e.value.detail


def test_a_gap_mid_stream_longer_than_the_stall_limit_is_a_timeout():
    lines = ndjson({"message": {"content": "Hi"}, "done": False}, {"message": {"content": "!"}, "done": True})
    transport, _ = streamed(lines, delays=[0, 1.0])              # stall limit 0.2 s, first-chunk limit 0.5 s
    with pytest.raises(ProviderError) as e:
        ollama(transport).chat_stream(MSGS, TOOLS, lambda p: None)
    assert e.value.kind is Failure.TIMEOUT and "stalled" in e.value.detail


def test_the_watchdog_interrupts_a_read_that_is_blocked_on_a_real_socket():
    """A mock stream can only be checked between chunks; a real server that goes silent leaves the reader blocked
    in recv(). Closing the response from the watchdog thread must end that read promptly."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    release = threading.Event()

    def serve():
        conn, _ = server.accept()
        conn.recv(65536)
        first = json.dumps({"message": {"content": "Hi"}, "done": False}).encode() + b"\n"
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\n\r\n"
                     + f"{len(first):x}\r\n".encode() + first + b"\r\n")
        release.wait(10)                                         # then silence, connection open
        conn.close()
    threading.Thread(target=serve, daemon=True).start()
    client = OllamaChat(f"http://127.0.0.1:{server.getsockname()[1]}", "m", first_chunk_timeout_s=2,
                        stall_timeout_s=0.3)
    pieces, sink = collect()
    started = time.monotonic()
    try:
        with pytest.raises(ProviderError) as e:
            client.chat_stream(MSGS, TOOLS, sink)
    finally:
        release.set()
        server.close()
    assert e.value.kind is Failure.TIMEOUT
    assert pieces == ["Hi"]
    # Caught by the 0.3 s stall limit, not the 2 s first-chunk limit (a watcher still sleeping on the first-chunk
    # deadline would pass a looser bound), and not the 120 s read timeout or the server's 10 s silence.
    assert time.monotonic() - started < 1.5


# ---------------------------------------------------------------- the gateway: fall back only before text

class FakeStreamer:
    """Script items: ("ok", pieces) streams them and returns; ("fail", pieces, Failure) streams, then raises."""

    def __init__(self, name, *script):
        self.name, self.script, self.calls = name, list(script), 0

    def chat(self, messages, tools):
        raise AssertionError("the gateway should stream")

    def chat_stream(self, messages, tools, on_text):
        self.calls += 1
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        for piece in item[1]:
            on_text(piece)
        if item[0] == "fail":
            raise ProviderError(self.name, item[2], "scripted")
        return LLMReply(content="".join(item[1]))


def gateway(*fakes, failures=3):
    sleeps = []
    providers = [Provider(f.name, f, f"{f.name}-model", CircuitBreaker(failures, 30, lambda: 0.0)) for f in fakes]
    return FallbackChat(providers, RetryPolicy(attempts=3), sleep=sleeps.append, rand=lambda: 0.5), sleeps


def test_failure_before_any_text_falls_back_invisibly():
    local = FakeStreamer("local", ("fail", [], Failure.UNREACHABLE))
    cloud = FakeStreamer("cloud", ("ok", ["Hi", " there"]))
    gw, _ = gateway(local, cloud)
    pieces, sink = collect()
    reply = gw.chat_stream(MSGS, [], sink)
    assert pieces == ["Hi", " there"] and reply.provider == "cloud"
    assert reply.first_token_ms is not None and reply.first_token_ms <= reply.latency_ms


def test_retryable_failure_before_any_text_is_retried_on_the_same_provider():
    local = FakeStreamer("local", ("fail", [], Failure.SERVER_ERROR), ("ok", ["Hi"]))
    gw, sleeps = gateway(local, FakeStreamer("cloud", ("ok", ["never"])))
    pieces, sink = collect()
    assert gw.chat_stream(MSGS, [], sink).provider == "local"
    assert local.calls == 2 and len(sleeps) == 1 and pieces == ["Hi"]


@pytest.mark.parametrize("kind", [Failure.SERVER_ERROR, Failure.TIMEOUT, Failure.UNREACHABLE])
def test_failure_after_text_is_cut_off_not_retried_and_not_spliced_with_another_model(kind):
    local = FakeStreamer("local", ("fail", ["Your balance is"], kind))
    cloud = FakeStreamer("cloud", ("ok", ["something else"]))
    gw, sleeps = gateway(local, cloud)
    pieces, sink = collect()
    with pytest.raises(StreamCutOff) as e:
        gw.chat_stream(MSGS, [], sink)
    assert e.value.shown == "Your balance is" and e.value.provider == "local"
    assert pieces == ["Your balance is"]                         # nothing from the other model
    assert local.calls == 1 and cloud.calls == 0 and sleeps == []


def test_cut_offs_count_against_the_providers_breaker():
    local = FakeStreamer("local", ("fail", ["Hi"], Failure.TIMEOUT))
    gw, _ = gateway(local, failures=2)
    for _ in range(2):
        with pytest.raises(StreamCutOff):
            gw.chat_stream(MSGS, [], lambda p: None)
    assert gw.providers[0].breaker.state == CircuitBreaker.OPEN


# ---------------------------------------------------------------- the agent

class ScriptedStreamingLLM:
    """Agent-level fake: streams the given pieces per call, then returns the reply (or raises)."""

    def __init__(self, *turns):
        self.turns = list(turns)

    def chat(self, messages, tools):
        raise AssertionError("the agent should stream when given on_text")

    def chat_stream(self, messages, tools, on_text):
        pieces, outcome = self.turns.pop(0)
        for p in pieces:
            on_text(p)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def tools():
    return ToolRegistry([balance_tool(fake_ledger(), ACCOUNT)])


def test_agent_streams_the_answer_and_runs_tools_only_with_complete_calls():
    llm = ScriptedStreamingLLM(
        ([], LLMReply("", [ToolCall("get_balance", {})], first_token_ms=None)),
        (["Your balance ", "is ₹1,250.00."], LLMReply("Your balance is ₹1,250.00.", first_token_ms=812.0)))
    pieces, sink = collect()
    result = Agent(llm, tools(), on_text=sink).run("balance?")
    assert result.stopped_reason == "answered"
    assert "".join(pieces) == result.answer
    assert [s.kind for s in result.steps] == ["tool_call", "tool_result", "answer"]
    assert result.llm_calls[-1]["first_token_ms"] == 812.0


def test_agent_says_plainly_when_the_answer_was_cut_off():
    llm = ScriptedStreamingLLM(
        (["Your balance is"], StreamCutOff("local", ProviderError("local", Failure.TIMEOUT, "stalled"), "Your balance is")))
    result = Agent(llm, tools(), on_text=lambda p: None).run("balance?")
    assert result.stopped_reason == "answer_cut_off"
    assert "cut off" in result.answer and "don't rely" in result.answer


def test_agent_without_on_text_does_not_stream():
    class NonStreaming:
        def chat(self, messages, tools):
            return LLMReply("Hello")

        def chat_stream(self, *a):
            raise AssertionError("not asked to stream")
    assert Agent(NonStreaming(), tools()).run("hi").answer == "Hello"
