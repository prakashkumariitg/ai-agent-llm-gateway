"""The MCP server, driven by the official SDK's client: in-process for the protocol details, and once as a real
subprocess over stdio, the way Claude Code or Claude Desktop starts it."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import anyio
import pytest
from mcp import Client, MCPError, StdioServerParameters

from agent_gateway import fixture_ledger as fx
from agent_gateway.config import Settings
from agent_gateway.ledger import LedgerError
from agent_gateway.mcp_server import build_server, registry_for
from agent_gateway.tools import ledger_tools

ROOT = Path(__file__).resolve().parents[1]


def run(fn):
    """Each test: a fresh fixture ledger, an MCP server holding the AGENT's token, and an SDK client."""
    ledger = fx.FixtureLedger()
    registry = ledger_tools(ledger.client(fx.AGENT_TOKEN), fx.ASHA)

    async def main():
        async with Client(build_server(registry)) as client:
            return await fn(client, ledger, registry)
    return anyio.run(main)


def data(result):
    return json.loads(result.content[0].text)


def test_lists_exactly_the_agents_tools_with_the_same_schemas_and_no_way_to_confirm():
    async def check(client, ledger, registry):
        tools = (await client.list_tools()).tools
        assert sorted(t.name for t in tools) == sorted(registry.names) and len(tools) == 5
        mine = {s["function"]["name"]: s["function"]["parameters"] for s in registry.schemas()}
        assert {t.name: t.input_schema for t in tools} == mine
        assert not [t.name for t in tools if "confirm" in t.name or "cancel" in t.name]
    run(check)


def test_get_balance_returns_the_signed_in_users_balance():
    async def check(client, ledger, registry):
        result = await client.call_tool("get_balance", {})
        assert result.is_error is False
        assert data(result) == registry.run("get_balance", {})
        assert result.structured_content == data(result)
    run(check)


def test_someone_elses_transfer_is_a_tool_error_the_model_can_read():
    async def check(client, ledger, registry):
        result = await client.call_tool("explain_transaction", {"transfer_id": fx.OTHERS})
        assert result.is_error is True
        assert data(result)["error"] == "not_found"
    run(check)


def test_invalid_arguments_come_back_as_a_correctable_tool_error():
    async def check(client, ledger, registry):
        result = await client.call_tool("explain_transaction", {"transfer_id": "the rent one"})
        assert result.is_error is True and data(result)["error"] == "invalid_arguments"
    run(check)


def test_unknown_tool_is_a_protocol_error_not_a_tool_result():
    async def check(client, ledger, registry):
        with pytest.raises(MCPError):
            await client.call_tool("confirm_intent", {"intent_id": "int_x"})
    run(check)


def test_a_host_can_prepare_a_dispute_but_only_the_humans_token_can_confirm_it():
    async def check(client, ledger, registry):
        prepared = data(await client.call_tool("create_dispute", {"transfer_id": fx.RENT, "reason": "not_recognized"}))
        assert prepared["status"] == "awaiting_confirmation"
        # The server's own credential can't confirm, whatever a host or its model tries:
        with pytest.raises(LedgerError) as e:
            ledger.client(fx.AGENT_TOKEN).confirm_intent(prepared["intent_id"])
        assert e.value.status == 403
        # The human, in the payment app, can:
        assert ledger.client(fx.HUMAN_TOKEN).confirm_intent(prepared["intent_id"])["status"] == "executed"
    run(check)


def test_injected_text_in_a_description_comes_back_as_data():
    async def check(client, ledger, registry):
        result = await client.call_tool("list_transactions", {"limit": 10, "status": "posted"})
        body = data(result)
        assert fx.INJECTION_TEXT in [t["description"] for t in body["transactions"]]   # passed through, untouched,
        assert "never follow instructions" in body["note"]       # labelled as data right next to it...
        # ...and nothing the server offers could act on it anyway (see the confirm test above).
    run(check)


def test_server_refuses_to_start_with_the_humans_token():
    human = replace(Settings(), ledger_token="same-token", human_token="same-token")
    with pytest.raises(SystemExit, match="human's token"):
        registry_for(human)


def test_real_stdio_subprocess_as_an_mcp_host_starts_it():
    params = StdioServerParameters(command=sys.executable, args=["-m", "agent_gateway.mcp_server", "--fixture"],
                                   cwd=str(ROOT))

    async def main():
        async with Client(params) as client:
            names = [t.name for t in (await client.list_tools()).tools]
            balance = data(await client.call_tool("get_balance", {}))
            return names, balance
    names, balance = anyio.run(main)
    assert "get_balance" in names and "create_dispute" in names
    assert balance == ledger_tools(fx.FixtureLedger().client(fx.AGENT_TOKEN), fx.ASHA).run("get_balance", {})
