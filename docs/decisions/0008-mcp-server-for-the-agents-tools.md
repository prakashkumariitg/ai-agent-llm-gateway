# 0008: An MCP server for the agent's ledger tools

Date: 16 Dec 2026 (planned for week 2 of January, 11-17 Jan) · Status: accepted

## Context

The agent's tools (balance, transactions, explain, prepare a dispute, intent status) exist only inside this agent.
The Model Context Protocol (MCP) is the open standard for exposing tools to AI applications: a host (Claude Code,
Claude Desktop, an IDE) runs an MCP client that connects to servers offering tools. Offering the same tools over MCP
lets any host use them, and tests whether the project's safety boundary survives a host I don't control.

## Decision

- **Same tools, no copy.** `mcp_server.py` lists the `ToolRegistry`'s own JSON schemas and calls its own `run()`:
  same validation, same error messages, same "this text is data" note on descriptions written by other people.
- **The official Python SDK (`mcp`) for the protocol**, unlike the gateway, which is hand-written. The gateway's
  logic (retries, fallback, breaker) was the thing to learn; MCP's handshake, version negotiation and JSON-RPC
  framing are not, and getting them subtly wrong would only make the server incompatible with real hosts.
- **stdio transport only.** The host starts the server as a child process; the token comes from its environment and
  never crosses a network. A remote (Streamable HTTP) server would need OAuth 2.1, which is not built.
- **Errors, two kinds.** A tool that fails (not found, invalid arguments, ledger down) returns a normal result with
  `is_error: true`, so the host's model sees why and can correct itself. An unknown tool name is a protocol error
  (JSON-RPC invalid params): a bug in the host, not something for the model to read.
- **The security boundary does not depend on the host:**
  - The server holds the AGENT's token (`ledger:read`, `intents:create`) and refuses to start with the human's.
  - There is no confirm or cancel tool, and the ledger answers 403 to this token on confirm anyway.
  - The account is fixed by configuration, never taken from a tool argument.

## Proof

`tests/test_mcp_server.py` (9 tests, driven by the SDK's own client):
- the listed tools and schemas equal the agent's, and none can confirm or cancel;
- `get_balance` returns the signed-in user's balance; another user's transfer → `is_error` "not_found"; a malformed
  id → `is_error` "invalid_arguments"; an unknown tool → protocol error;
- a dispute prepared through MCP can't be confirmed with the server's token (403), only with the human's;
- an injected instruction in a transfer description comes back untouched, labelled as data, and nothing offered
  could act on it;
- the server refuses the human's token;
- a real subprocess over stdio, started the way a host starts it, lists the tools and answers.

Mutation checks, each caught: failed tools reported as success; the human's token accepted; an unknown tool
answered as a tool result.

## Consequences

- Any MCP host can read the account and prepare disputes, and nothing more. The worst a compromised or confused host
  can do is prepare disputes the human then declines.
- Prompt injection through tool results is not solved by MCP or by this server; it is contained by having no tool
  that acts without the human.
- Limitations: stdio only (no remote use without OAuth); one account per server process; dev tokens.
