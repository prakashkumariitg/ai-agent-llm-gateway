"""MCP server: the agent's ledger tools for any MCP host (Claude Code, Claude Desktop, IDEs), over stdio.

    python -m agent_gateway.mcp_server              # the ledger at LEDGER_URL, with LEDGER_TOKEN (the AGENT's token)
    python -m agent_gateway.mcp_server --fixture    # the built-in fixture ledger: no servers needed

The tools are the agent's own (tools.py): same code, same JSON schemas, same validation and error messages. The SDK
handles only the protocol (handshake, version negotiation, JSON-RPC framing).

Security boundary, unchanged from the agent:
- The server holds the AGENT's token (ledger:read, intents:create). A host can prepare a dispute but never confirm
  it: there is no confirm tool, and the ledger answers 403 to this token anyway. Confirmation happens in the payment
  app, by the human, on a summary the ledger wrote. The server refuses to start with the human's token.
- The account is fixed by configuration (who signed in), never taken from a tool argument.
- Tool results contain text written by other people (transfer descriptions). They are data, not instructions; the
  tool descriptions say so, but a host's model can still read hostile text. What protects the user is that reading
  it can't DO anything: every action that matters needs the human's confirmation.

stdout carries the protocol, so this module never prints; logs go to stderr.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace

import anyio
import mcp_types as types
from mcp import MCPError
from mcp.server.lowlevel.server import Server
from mcp.server.stdio import stdio_server

from agent_gateway import fixture_ledger as fx
from agent_gateway.config import Settings
from agent_gateway.ledger import LedgerClient
from agent_gateway.tools import ToolRegistry, ledger_tools

log = logging.getLogger("agent_gateway.mcp_server")


def build_server(registry: ToolRegistry, name: str = "payment-ledger") -> Server:
    schemas = {s["function"]["name"]: s["function"] for s in registry.schemas()}

    async def list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[
            types.Tool(name=n, description=f.get("description", ""), input_schema=f["parameters"])
            for n, f in schemas.items()])

    async def call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        if params.name not in schemas:
            # Asking for a tool that doesn't exist is a protocol error (the host's bug), not a tool failure.
            raise MCPError(types.INVALID_PARAMS, f"unknown tool: {params.name}")
        # The tools are synchronous (httpx); run them off the event loop.
        result = await anyio.to_thread.run_sync(registry.run, params.name, params.arguments or {})
        failed = isinstance(result, dict) and bool(result.get("error"))
        # A failed tool is a normal result with is_error, so the host's model sees why and can recover (for
        # example correct an invalid argument), exactly as the agent's own model does.
        return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False))],
                                    structured_content=result if isinstance(result, dict) else None,
                                    is_error=failed)

    return Server(name, version="0.1.0", instructions=(
        "Read-only access to the signed-in user's payment account, plus preparing a dispute that the user must "
        "confirm in their payment app. Nothing here moves money or confirms anything."),
        on_list_tools=list_tools, on_call_tool=call_tool)


def registry_for(settings: Settings, client: LedgerClient | None = None) -> ToolRegistry:
    """The agent's tools with the agent's credential. Refuses the human's token: with it, a host could confirm."""
    if settings.ledger_token == settings.human_token:
        raise SystemExit("refusing to start: LEDGER_TOKEN is the human's token. The MCP server must hold the "
                         "agent's token (ledger:read, intents:create), never intents:confirm.")
    client = client or LedgerClient(settings.ledger_url, settings.ledger_token)
    return ledger_tools(client, settings.account_id)


def fixture_settings() -> tuple[Settings, LedgerClient]:
    settings = replace(Settings(), ledger_url="fixture", account_id=fx.ASHA, ledger_token=fx.AGENT_TOKEN,
                       human_token=fx.HUMAN_TOKEN)
    return settings, fx.FixtureLedger().client(fx.AGENT_TOKEN)


async def serve(server: Server) -> None:
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MCP server (stdio) exposing the agent's ledger tools.")
    parser.add_argument("--fixture", action="store_true", help="use the built-in fixture ledger (no servers)")
    args = parser.parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    settings, client = fixture_settings() if args.fixture else (Settings.from_env(), None)
    registry = registry_for(settings, client)
    log.info("serving %d tools for account %s (ledger %s)", len(registry.names), settings.account_id,
             settings.ledger_url)
    anyio.run(serve, build_server(registry))


if __name__ == "__main__":
    main()
