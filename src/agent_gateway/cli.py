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
from agent_gateway.semantic_cache import CachedAgent, OllamaEmbedder, PgVectorStore, SemanticCache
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


def build_agent(settings: Settings, clients: ClientFactory, on_step=None, on_text=None) -> Agent:
    return Agent(build_llm(settings),
                 ledger_tools(clients(settings.ledger_token), settings.account_id), on_step=on_step,
                 on_text=on_text)


class StreamPrinter:
    """Prints streamed answer text as it arrives, on an 'agent:' line that the next step line closes."""

    def __init__(self, started: float) -> None:
        self.started = started
        self.open = False
        self.turn_text = ""                            # text streamed since the last step: the answer, if final

    def text(self, piece: str) -> None:
        if not self.open:
            print(f"[{time.monotonic() - self.started:5.1f}s] agent: ", end="")
            self.open = True
        self.turn_text += piece
        print(piece, end="", flush=True)

    def end_line(self) -> None:
        if self.open:
            print()
            self.open = False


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
    parser.add_argument("--no-stream", action="store_true", help="print the answer only when it is complete")
    parser.add_argument("--cache", action="store_true", help="semantic cache in pgvector ([cache] in gateway.toml)")
    args = parser.parse_args(argv)
    tracing = setup_tracing("agent-gateway")           # only if TRACING_EXPORT=true; otherwise a no-op
    settings = Settings.from_env()
    settings, clients = fixture_setup(settings) if args.fixture else (settings, real_ledger(settings))
    started = time.monotonic()
    printer = StreamPrinter(started)

    def show(step: Step) -> None:
        printer.end_line()
        t = f"[{time.monotonic() - started:5.1f}s]"
        if step.kind == "tool_call":
            print(f"{t} model asks for tool: {step.name}({json.dumps(step.data)})")
        elif step.kind == "tool_result":
            print(f"{t} tool result:          {json.dumps(step.data, ensure_ascii=False)}")
        elif step.kind == "correction":
            print(f"{t} correction: model wrote a tool call as text; asked it to use a real call"
                  + (" (the text above was not the answer)" if printer.turn_text else ""))
        elif step.kind == "stopped":
            print(f"{t} STOPPED: {step.name}")
        if step.kind != "answer":
            printer.turn_text = ""                     # what was streamed so far wasn't the final answer

    print(f"models={build_llm(settings).model}  ledger={settings.ledger_url}  account={settings.account_id}")
    print(f"user: {args.question}")
    limiter = load_limiter(read_config(env=dict(os.environ)), dict(os.environ))
    # The signed-in account is the rate-limit key: it comes from authentication, never from the request.
    inner = build_agent(settings, clients, on_step=show, on_text=None if args.no_stream else printer.text)
    config = read_config(env=dict(os.environ))
    cached = None
    if args.cache:
        from agent_gateway.gateway import expand
        c = {k: expand(v, dict(os.environ)) for k, v in config.get("cache", {}).items()}
        cache = SemanticCache(OllamaEmbedder(settings.ollama_url, c.get("embed_model", "nomic-embed-text")),
                              PgVectorStore(c["db"]),
                              ledger_tools(clients(settings.ledger_token), settings.account_id),
                              float(c.get("threshold", 0.94)))
        inner = cached = CachedAgent(inner, cache, settings.account_id)   # the user from sign-in, never the text
    agent = RateLimitedAgent(inner, limiter, settings.account_id)
    result, record = run_observed(agent, args.question, settings.account_id)
    if printer.turn_text.strip() == result.answer.strip():
        printer.end_line()                             # the answer is already on screen, streamed
    else:
        printer.end_line()
        print(f"agent: {result.answer}")
    if cached is not None and cached.last_lookup is not None:
        lk = cached.last_lookup
        timing = ", ".join(f"{k} {v:.0f} ms" for k, v in lk.ms.items())
        sim = f"similarity {lk.similarity:.3f}" if lk.similarity is not None else "no stored question"
        print(f"(cache: {lk.reason}, {sim}" + (f" to {lk.entry.question!r}" if lk.entry else "") + f"; {timing})")
    answered_by = ", ".join(result.providers) or "-"
    first = record.get("answer_first_token_ms")
    print(f"({result.stopped_reason}, {time.monotonic() - started:.1f}s"
          + (f", answer's first words after {first / 1000:.1f}s of its model call" if first is not None else "")
          + f", model calls answered by: {answered_by})")
    d = agent.last_decision
    print(f"(rate limit: {'allowed' if d.allowed else 'refused'}, {d.remaining:.2f} of {d.limit} tokens left"
          + (", Redis down: local bucket used" if limiter.fail_open_count else "") + ")")
    print(f"request log: {json.dumps(record)}")
    app_confirmation(settings, clients, result, args.confirm)
    if tracing is not None:
        tracing.shutdown()      # flush queued spans: a short-lived CLI would otherwise exit before they're sent


if __name__ == "__main__":
    main()
