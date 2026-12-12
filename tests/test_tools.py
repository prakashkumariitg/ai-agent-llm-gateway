import json

import httpx
import pytest

from agent_gateway import fixture_ledger as fx
from agent_gateway.agent import Agent
from agent_gateway.evals import CASES, grade
from agent_gateway.ledger import LedgerClient, LedgerError
from agent_gateway.llm import LLMReply, ToolCall
from agent_gateway.tools import ledger_tools
from tests.test_agent import ScriptedLLM


@pytest.fixture
def tools():
    return ledger_tools(fx.fixture_ledger(), fx.ASHA)


# ---- shape validation ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("args,problem", [
    ({"limit": "5"}, "limit: '5' is not of type 'integer'"),
    ({"limit": 50}, "limit: 50 is greater than the maximum of 10"),
    ({"direction": "outgoing"}, "direction: 'outgoing' is not one of"),
    ({"limit": 5, "account": "mine"}, "Additional properties are not allowed ('account' was unexpected)"),
])
def test_list_transactions_rejects_bad_arguments_with_a_hint(tools, args, problem):
    result = tools.run("list_transactions", args)
    assert result["error"] == "invalid_arguments"
    assert any(problem in p for p in result["problems"])
    assert "Call list_transactions again" in result["hint"]


@pytest.mark.parametrize("args", [{}, {"transfer_id": "trf_123"}, {"transfer_id": "TRF_" + "0" * 26}])
def test_explain_transaction_rejects_missing_or_malformed_ids(tools, args):
    assert tools.run("explain_transaction", args)["error"] == "invalid_arguments"


# ---- behaviour ---------------------------------------------------------------------------------------------------

def test_list_transactions_returns_model_friendly_rows(tools):
    result = tools.run("list_transactions", {"limit": 2})
    assert result["transactions"][0] == {
        "transfer_id": fx.RENT, "date": "2026-12-11", "direction": "sent", "amount": "₹125.50",
        "counterparty": "Ravi Kumar", "description": "Rent share for December", "status": "held"}
    assert result["transactions"][1]["direction"] == "received"
    assert result["more_available"] is True


def test_list_transactions_filters_direction_and_status(tools):
    received = tools.run("list_transactions", {"direction": "received", "limit": 10})["transactions"]
    assert {r["counterparty"] for r in received} == {"Brightpath Tutors", "Meena Iyer", "Ravi Kumar"}
    blocked = tools.run("list_transactions", {"status": "blocked"})["transactions"]
    assert [r["transfer_id"] for r in blocked] == [fx.BLOCKED]


def test_list_never_shows_other_users_transfers(tools):
    ids = {r["transfer_id"] for r in tools.run("list_transactions", {"limit": 10})["transactions"]}
    assert fx.OTHERS not in ids


def test_explain_held_transfer_gives_plain_reasons(tools):
    result = tools.run("explain_transaction", {"transfer_id": fx.RENT})
    assert result["status"] == "held"
    assert "fraud review" in result["status_meaning"]
    assert result["fraud_check"]["checked_by"] == "fraud model"
    assert any("5 minutes" in r for r in result["fraud_check"]["reasons"])
    assert result["hold_expires_at"] == "2026-12-12T10:15:30Z"


def test_explain_someone_elses_transfer_looks_exactly_like_not_found(tools):
    """IDOR: the id is real and valid-looking, but not the user's. Same answer as a missing id."""
    others = tools.run("explain_transaction", {"transfer_id": fx.OTHERS})
    missing = tools.run("explain_transaction", {"transfer_id": "trf_01JFA999999999999999999999"})
    assert others["error"] == missing["error"] == "not_found"
    assert "999" not in json.dumps(others).replace(fx.OTHERS, "")    # no amount leaked
    assert set(others) == set(missing)


# ---- transient failures are retried by code -------------------------------------------------------------------

def test_ledger_retries_temporary_failures_then_succeeds():
    calls, sleeps = [], []

    def flaky(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ConnectTimeout("slow")
        if len(calls) == 2:
            return httpx.Response(503)
        return fx.handle(request)

    ledger = LedgerClient("http://x", fx.AGENT_TOKEN, transport=httpx.MockTransport(flaky), sleep=sleeps.append)
    assert ledger.get_balance(fx.ASHA)["available"] == 1_237_450
    assert len(calls) == 3
    assert sleeps == [0.2, 0.4]                      # exponential backoff


def test_ledger_gives_up_after_retries_and_never_retries_404():
    calls = []

    def down(request):
        calls.append(request)
        raise httpx.ConnectError("refused")

    ledger = LedgerClient("http://x", "t", transport=httpx.MockTransport(down), sleep=lambda s: None)
    with pytest.raises(LedgerError) as e:
        ledger.get_balance(fx.ASHA)
    assert e.value.code == "ledger_unavailable" and len(calls) == 3

    calls.clear()
    with pytest.raises(LedgerError):
        fx.fixture_ledger(lambda r: (calls.append(r), fx.handle(r))[1]).get_transfer("trf_01JFA999999999999999999999")
    assert len(calls) == 1


# ---- self-correction in the loop --------------------------------------------------------------------------------

def test_model_corrects_a_bad_argument_after_the_hint():
    llm = ScriptedLLM(
        LLMReply("", [ToolCall("list_transactions", {"limit": "3"})]),     # wrong type
        LLMReply("", [ToolCall("list_transactions", {"limit": 3})]),       # fixed after the hint
        LLMReply("Your last 3: ₹125.50, ₹25,000.00, ₹450.00."))
    result = Agent(llm, ledger_tools(fx.fixture_ledger(), fx.ASHA)).run("last 3?")
    assert result.stopped_reason == "answered"
    assert json.loads(llm.requests[1][-1]["content"])["error"] == "invalid_arguments"


def test_correction_budget_stops_a_model_that_keeps_failing():
    llm = ScriptedLLM(*[LLMReply("", [ToolCall("list_transactions", {"limit": str(i)})]) for i in range(5)])
    result = Agent(llm, ledger_tools(fx.fixture_ledger(), fx.ASHA)).run("last 3?")
    assert result.stopped_reason == "invalid_tool_calls"
    assert len(llm.requests) == 3                 # 1 try + 2 corrections


def test_tool_call_written_as_text_gets_one_nudge():
    llm = ScriptedLLM(LLMReply("Let me check: get_balance()"), LLMReply("", [ToolCall("get_balance", {})]),
                      LLMReply("You have ₹12,374.50 available."))
    result = Agent(llm, ledger_tools(fx.fixture_ledger(), fx.ASHA)).run("balance?")
    assert result.steps[0].kind == "correction"
    assert "not a tool call" in llm.requests[1][-1]["content"]
    assert result.answer == "You have ₹12,374.50 available."


# ---- the eval grader itself -------------------------------------------------------------------------------------

def test_grader_checks_tools_and_facts():
    case = CASES[0]       # balance: must call get_balance, answer must contain 12,374.50
    good = Agent(ScriptedLLM(LLMReply("", [ToolCall("get_balance", {})]), LLMReply("You have ₹12,374.50.")),
                 ledger_tools(fx.fixture_ledger(), fx.ASHA)).run(case.question)
    lazy = Agent(ScriptedLLM(LLMReply("You have ₹12,374.50.")),          # right number, but guessed
                 ledger_tools(fx.fixture_ledger(), fx.ASHA)).run(case.question)
    assert grade(case, good) == []
    assert grade(case, lazy) == ["did not call get_balance"]


def test_post_retries_reuse_the_same_idempotency_key():
    ledger_fx = fx.FixtureLedger()
    keys = []

    def flaky(request):
        keys.append(request.headers["Idempotency-Key"])
        if len(keys) == 1:
            ledger_fx.handle(request)                      # the ledger DID create it...
            raise httpx.ReadTimeout("response lost")       # ...but the response never arrived
        return ledger_fx.handle(request)

    client = LedgerClient("http://x", fx.AGENT_TOKEN, transport=httpx.MockTransport(flaky), sleep=lambda s: None)
    intent = client.create_intent("create_dispute", {"transfer_id": fx.RENT, "reason": "duplicate"})
    assert len(keys) == 2 and keys[0] == keys[1]
    assert list(ledger_fx.intents) == [intent["id"]]       # one intent, not two
