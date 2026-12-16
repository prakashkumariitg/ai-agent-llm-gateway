import json

import httpx
import pytest

from agent_gateway.agent import Agent
from agent_gateway.ledger import LedgerClient
from agent_gateway.llm import LLMReply, OllamaChat, ToolCall, strip_thinking
from agent_gateway.money import format_inr
from agent_gateway.tools import ToolRegistry, balance_tool

ACCOUNT = "acc_01JF8Q2Z7X3M9K4T6V5B1N0C2D"
BALANCE = {"account_id": ACCOUNT, "currency": "INR", "posted": 500000, "pending_debits": 12550,
           "available": 487450, "as_of": "2026-12-11T10:15:30Z"}


class ScriptedLLM:
    """Fake model: returns the scripted replies in order and records every request."""

    def __init__(self, *replies: LLMReply) -> None:
        self.replies = list(replies)
        self.requests: list[list[dict]] = []

    def chat(self, messages, tools):
        self.requests.append([dict(m) for m in messages])
        return self.replies.pop(0)


def fake_ledger(status=200, body=None, seen=None) -> LedgerClient:
    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(status, json=BALANCE if body is None else body)
    return LedgerClient("http://ledger", "test-token", transport=httpx.MockTransport(handle))


def call(name="get_balance", args=None) -> LLMReply:
    return LLMReply("", [ToolCall(name, {} if args is None else args)])


def agent(llm, ledger=None, **kw) -> Agent:
    return Agent(llm, ToolRegistry([balance_tool(ledger or fake_ledger(), ACCOUNT)]), **kw)


def test_answers_balance_question_using_the_tool():
    seen = []
    llm = ScriptedLLM(call(), LLMReply("Your available balance is ₹4,874.50."))

    result = agent(llm, fake_ledger(seen=seen)).run("What's my balance?")

    assert result.stopped_reason == "answered"
    assert result.answer == "Your available balance is ₹4,874.50."
    # The tool hit the right endpoint, for the signed-in user's account, with the token.
    assert seen[0].url.path == f"/v1/accounts/{ACCOUNT}/balance"
    assert seen[0].headers["Authorization"] == "Bearer test-token"
    # The model's second turn saw the tool result, in rupees.
    tool_msg = llm.requests[1][-1]
    assert tool_msg["role"] == "tool"
    assert json.loads(tool_msg["content"])["available"] == "₹4,874.50"
    assert [s.kind for s in result.steps] == ["tool_call", "tool_result", "answer"]


def test_unknown_tool_is_reported_back_to_the_model_not_crashed():
    llm = ScriptedLLM(call("transfer_money", {"amount": 100}), LLMReply("I can't do that."))

    result = agent(llm).run("Send ₹1 to Ravi")

    result_msg = json.loads(llm.requests[1][-1]["content"])
    assert result_msg["error"] == "unknown_tool"
    assert "get_balance" in result_msg["hint"]
    assert result.stopped_reason == "answered"


def test_non_object_arguments_are_rejected():
    llm = ScriptedLLM(call("get_balance", "not json"), LLMReply("Sorry."))
    agent(llm).run("balance?")
    assert "must be a JSON object" in json.loads(llm.requests[1][-1]["content"])["problems"][0]


def test_ledger_error_becomes_a_tool_error():
    ledger = fake_ledger(404, {"code": "not_found", "detail": "account does not exist"})
    llm = ScriptedLLM(call(), LLMReply("I couldn't fetch your balance."))

    agent(llm, ledger).run("balance?")

    result = json.loads(llm.requests[1][-1]["content"])
    assert result == {"error": "ledger_error", "detail": "the ledger returned 404 not_found"}


def test_repeated_call_is_not_rerun_and_the_model_is_pointed_at_the_result():
    seen = []
    llm = ScriptedLLM(call(), call(), LLMReply("Your available balance is ₹4,874.50."))

    result = agent(llm, fake_ledger(seen=seen)).run("balance?")

    assert result.stopped_reason == "answered"
    assert len(seen) == 1                                       # the ledger was called once
    assert json.loads(llm.requests[2][-1]["content"])["error"] == "repeated_call"


def test_repeating_beyond_the_correction_budget_stops_the_loop():
    llm = ScriptedLLM(*[call() for _ in range(5)])
    result = agent(llm).run("balance?")
    assert result.stopped_reason == "repeated_call"
    assert "couldn't complete" in result.answer


def test_only_the_first_of_several_calls_in_one_turn_runs():
    llm = ScriptedLLM(LLMReply("", [ToolCall("get_balance", {}), ToolCall("made_up_tool", {"x": 1})]),
                      LLMReply("Your available balance is ₹4,874.50."))

    result = agent(llm).run("balance?")

    assert [s.name for s in result.steps if s.kind == "tool_call"] == ["get_balance"]
    assert len(llm.requests[1][-2]["tool_calls"]) == 1          # history holds only the call that ran
    assert "error" not in json.loads(llm.requests[1][-1]["content"])


def test_max_steps_stops_the_loop():
    llm = ScriptedLLM(*[call(args={"n": i}) for i in range(10)])
    result = agent(llm, max_steps=3, max_corrections=10).run("balance?")
    assert result.stopped_reason == "max_steps"
    assert len(llm.requests) == 3


def test_time_limit_stops_the_loop():
    times = iter([0.0, 0.0, 61.0])
    llm = ScriptedLLM(call(), call("get_balance", {"again": True}))
    result = agent(llm, clock=lambda: next(times)).run("balance?")
    assert result.stopped_reason == "timeout"


def test_stopping_after_preparing_a_request_says_so_in_the_ledgers_words():
    """Seen in the Day 21 demo: the intent was created, then the time limit hit, and the user was told to 'try
    again', which was false and invites a duplicate request."""
    from agent_gateway import fixture_ledger as fx
    from agent_gateway.tools import ledger_tools

    fixture = fx.FixtureLedger()
    times = iter([0.0, 0.0, 61.0])
    llm = ScriptedLLM(call("create_dispute", {"transfer_id": fx.RENT, "reason": "not_recognized"}))
    result = Agent(llm, ledger_tools(fixture.client(fx.AGENT_TOKEN), fx.ASHA),
                   clock=lambda: next(times)).run("dispute the rent")
    assert result.stopped_reason == "timeout"
    assert "needs your confirmation" in result.answer
    assert "Open a dispute on your ₹125.50 transfer to Ravi Kumar" in result.answer
    assert "try again" not in result.answer.lower()
    assert len(fixture.intents) == 1


def test_balance_tool_takes_no_account_argument():
    """The model can't choose whose balance to read: the schema has no account parameter."""
    schema = balance_tool(fake_ledger(), ACCOUNT).schema()["function"]["parameters"]
    assert schema["properties"] == {}
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize("paise,text", [
    (0, "₹0.00"), (5, "₹0.05"), (12550, "₹125.50"), (487450, "₹4,874.50"),
    (10_000_000, "₹1,00,000.00"), (1_234_567_800, "₹1,23,45,678.00"), (-12550, "-₹125.50"),
])
def test_format_inr(paise, text):
    assert format_inr(paise) == text


def test_strip_thinking():
    assert strip_thinking("Okay, the user wants...\n</think>\n\nYour balance is ₹10.00.") == "Your balance is ₹10.00."
    assert strip_thinking("<think>hmm</think>Answer") == "Answer"
    assert strip_thinking("Plain answer") == "Plain answer"


def test_ollama_client_sends_tools_and_parses_tool_calls():
    sent = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {
            "role": "assistant",
            "content": "reasoning...</think>\n",
            "tool_calls": [{"function": {"name": "get_balance", "arguments": "{\"x\": 1}"}}],
        }})

    reply = OllamaChat("http://ollama", "qwen3:4b", transport=httpx.MockTransport(handle)).chat(
        [{"role": "user", "content": "hi"}], [{"type": "function", "function": {"name": "get_balance"}}])

    # think=True only makes Ollama return the (always-on) reasoning separately; we never read it
    assert sent[0]["think"] is True and sent[0]["stream"] is False
    assert sent[0]["options"]["temperature"] == 0
    assert reply.content == ""
    assert reply.tool_calls == [ToolCall("get_balance", {"x": 1})]   # JSON-string arguments decoded


def test_model_failure_stops_cleanly_instead_of_crashing():
    class DownLLM:
        def chat(self, messages, tools):
            raise httpx.ReadTimeout("model server too slow")

    result = agent(DownLLM()).run("balance?")
    assert result.stopped_reason == "llm_unavailable"
    assert "couldn't complete" in result.answer
