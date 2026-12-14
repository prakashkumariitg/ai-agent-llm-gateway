"""Ask the agent a question and watch every step:  python -m agent_gateway "What's my balance?" """

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import replace

from agent_gateway import fixture_ledger as fx
from agent_gateway.agent import Agent, Step
from agent_gateway.config import Settings
from agent_gateway.gateway import FallbackChat, load_gateway, read_config
from agent_gateway.ledger import LedgerClient
from agent_gateway.ratelimit import RateLimitedAgent, load_limiter
from agent_gateway.telemetry import run_observed, setup_tracing
from agent_gateway.tools import ledger_tools

ClientFactory = Callable[[str], LedgerClient]       # token -> client


def real_ledger(settings: Settings) -> ClientFactory:
    return lambda token: LedgerClient(settings.ledger_url, token)


def build_llm(settings: Settings) -> FallbackChat:
    """The gateway from gateway.toml (AGENT_GATEWAY_CONFIG overrides the path); Settings' Ollama URL and model
    fill the local provider, so existing OLLAMA_URL / AGENT_MODEL overrides keep working."""
    env = {**os.environ, "OLLAMA_URL": settings.ollama_url, "AGENT_MODEL": settings.model}
    return load_gateway(env=env)


def build_agent(settings: Settings, clients: ClientFactory, on_step=None) -> Agent:
    return Agent(build_llm(settings),
                 ledger_tools(clients(settings.ledger_token), settings.account_id), on_step=on_step)


def fixture_setup(settings: Settings) -> tuple[Settings, ClientFactory]:
    """The in-process fixture ledger: known data, no servers needed."""
    fixture = fx.FixtureLedger()
    return (replace(settings, ledger_url="fixture", account_id=fx.ASHA, ledger_token=fx.AGENT_TOKEN,
                    human_token=fx.HUMAN_TOKEN), fixture.client)


def app_confirmation(settings: Settings, clients: ClientFactory, result, mode: str) -> None:
    """Plays the role of the payment app, OUTSIDE the AI. For each request the agent prepared, it fetches the
    ledger's own summary (never the model's words) and asks the human, then confirms with the human's token."""
    intent_ids = [s.data["intent_id"] for s in result.steps
                  if s.kind == "tool_result" and isinstance(s.data, dict)
                  and s.data.get("status") == "awaiting_confirmation" and "intent_id" in s.data]
    if not intent_ids:
        return
    app = clients(settings.human_token)                # the HUMAN's credential, not the agent's
    for intent_id in intent_ids:
        intent = app.get_intent(intent_id)
        print("\n=== Payment app (outside the AI) ===")
        print(f"The assistant prepared a request: {intent['summary']}")
        if mode == "ask":
            try:
                answer = input("Confirm? [y/N] ").strip().lower()
            except EOFError:
                answer = ""
        else:
            answer = "y" if mode == "yes" else "n"
            print(f"Confirm? [y/N] {answer}")
        if answer == "y":
            done = app.confirm_intent(intent_id)
            print(f"Confirmed by you. Status: {done['status']}; result: {done.get('result')}")
        else:
            app.cancel_intent(intent_id)
            print("Not confirmed: request cancelled. Nothing was filed.")


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")       # ₹ on Windows consoles
    parser = argparse.ArgumentParser(description="Ask the support agent a question.")
    parser.add_argument("question")
    parser.add_argument("--confirm", choices=["ask", "yes", "no"], default="ask",
                        help="how the payment-app step answers confirmation prompts (default: ask)")
    parser.add_argument("--fixture", action="store_true", help="use the built-in fixture ledger (no servers)")
    args = parser.parse_args(argv)
    tracing = setup_tracing("agent-gateway")           # only if TRACING_EXPORT=true; otherwise a no-op
    settings = Settings.from_env()
    settings, clients = fixture_setup(settings) if args.fixture else (settings, real_ledger(settings))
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

    print(f"models={build_llm(settings).model}  ledger={settings.ledger_url}  account={settings.account_id}")
    print(f"user: {args.question}")
    limiter = load_limiter(read_config(env=dict(os.environ)), dict(os.environ))
    # The signed-in account is the rate-limit key: it comes from authentication, never from the request.
    agent = RateLimitedAgent(build_agent(settings, clients, on_step=show), limiter, settings.account_id)
    result, record = run_observed(agent, args.question, settings.account_id)
    print(f"agent: {result.answer}")
    answered_by = ", ".join(result.providers) or "-"
    print(f"({result.stopped_reason}, {time.monotonic() - started:.1f}s, model calls answered by: {answered_by})")
    d = agent.last_decision
    print(f"(rate limit: {'allowed' if d.allowed else 'refused'}, {d.remaining:.2f} of {d.limit} tokens left"
          + (", Redis down: local bucket used" if limiter.fail_open_count else "") + ")")
    print(f"request log: {json.dumps(record)}")
    app_confirmation(settings, clients, result, args.confirm)
    if tracing is not None:
        tracing.shutdown()      # flush queued spans: a short-lived CLI would otherwise exit before they're sent


if __name__ == "__main__":
    main()
