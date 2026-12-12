"""Ask the agent a question and watch every step:  python -m agent_gateway "What's my balance?" """

from __future__ import annotations

import argparse
import json
import sys
import time

from agent_gateway.agent import Agent, Step
from agent_gateway.config import Settings
from agent_gateway.ledger import LedgerClient
from agent_gateway.llm import OllamaChat
from agent_gateway.tools import ledger_tools


def build_agent(settings: Settings, on_step=None) -> Agent:
    ledger = LedgerClient(settings.ledger_url, settings.ledger_token)
    return Agent(OllamaChat(settings.ollama_url, settings.model), ledger_tools(ledger, settings.account_id),
                 on_step=on_step)


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")       # ₹ on Windows consoles
    parser = argparse.ArgumentParser(description="Ask the support agent a question.")
    parser.add_argument("question")
    args = parser.parse_args(argv)
    settings = Settings.from_env()
    started = time.monotonic()

    def show(step: Step) -> None:
        t = f"[{time.monotonic() - started:5.1f}s]"
        if step.kind == "tool_call":
            print(f"{t} model asks for tool: {step.name}({json.dumps(step.data)})")
        elif step.kind == "tool_result":
            print(f"{t} tool result:          {json.dumps(step.data, ensure_ascii=False)}")
        elif step.kind == "correction":
            print(f"{t} correction: model wrote a tool call as text; asked it to use a real call")
        elif step.kind == "stopped":
            print(f"{t} STOPPED: {step.name}")

    print(f"model={settings.model}  ledger={settings.ledger_url}  account={settings.account_id}")
    print(f"user: {args.question}")
    result = build_agent(settings, on_step=show).run(args.question)
    print(f"agent: {result.answer}")
    print(f"({result.stopped_reason}, {time.monotonic() - started:.1f}s)")


if __name__ == "__main__":
    main()
