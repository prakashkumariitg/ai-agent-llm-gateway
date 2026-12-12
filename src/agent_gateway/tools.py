"""Tools the model may ask for. The model only *requests* a call; this code decides and executes.

A tool's result is always a dict. Failures come back as {"error": ...} so the model can tell the user,
instead of crashing the loop or inventing data.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from agent_gateway.ledger import LedgerClient, LedgerError
from agent_gateway.money import format_inr


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict                    # JSON schema of the arguments
    handler: Callable[[dict], dict]

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description,
                             "parameters": self.parameters}}


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {t.name: t for t in tools}

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    def run(self, name: str, arguments: object) -> dict:
        tool = self._tools.get(name)
        if tool is None:
            return {"error": f"unknown tool '{name}'. Available tools: {sorted(self._tools)}"}
        if not isinstance(arguments, dict):
            return {"error": "arguments must be a JSON object"}
        try:
            return tool.handler(arguments)
        except LedgerError as e:
            return {"error": f"the ledger returned {e.status} {e.code}", "detail": e.detail}
        except Exception as e:  # noqa: BLE001 - any failure becomes a tool error the model can report
            return {"error": f"{name} failed: {type(e).__name__}"}


def balance_tool(ledger: LedgerClient, account_id: str) -> Tool:
    """No arguments: the account is the signed-in user's, fixed by the app. The model can't pick another."""

    def handler(_: dict) -> dict:
        b = ledger.get_balance(account_id)
        return {
            "available": format_inr(b["available"]),
            "posted": format_inr(b["posted"]),
            "pending_debits": format_inr(b["pending_debits"]),
            "as_of": b["as_of"],
            "note": "available = posted - pending_debits (money reserved by held transfers)",
        }

    return Tool(
        name="get_balance",
        description=("Get the signed-in user's current account balance. Returns rupee amounts: "
                     "'available' is what they can spend now; 'pending_debits' is money held for review."),
        parameters={"type": "object", "properties": {}, "required": []},
        handler=handler,
    )
