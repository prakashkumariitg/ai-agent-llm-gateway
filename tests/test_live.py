"""End-to-end against real Ollama + the Prism mock. Skipped unless AGENT_LIVE=1 (needs a GPU and the stack)."""

import os
from dataclasses import replace

import pytest

from agent_gateway.cli import build_agent, real_ledger
from agent_gateway.config import Settings

pytestmark = pytest.mark.skipif(os.getenv("AGENT_LIVE") != "1", reason="set AGENT_LIVE=1 to run")


def test_whats_my_balance_live():
    # This test checks Prism's example data, so it uses Prism whatever LEDGER_URL says (the real-ledger tests in
    # the same run may point LEDGER_URL at the real ledger).
    settings = replace(Settings.from_env(), ledger_url=os.getenv("PRISM_LEDGER_URL", "http://localhost:4010"),
                       account_id=Settings().account_id)
    result = build_agent(settings, real_ledger(settings)).run("What's my balance?")
    assert result.stopped_reason == "answered"
    assert [s.name for s in result.steps if s.kind == "tool_call"] == ["get_balance"]
    assert "4,874.50" in result.answer          # Prism's example: available 487450 paise


def test_openai_compatible_adapter_against_ollamas_v1_endpoint_live():
    """The cloud adapter's translation (call ids, string arguments, tool_call_id) against a real
    OpenAI-compatible server: Ollama's own /v1 endpoint, so no API key is needed."""
    from agent_gateway import fixture_ledger as fx
    from agent_gateway.agent import Agent
    from agent_gateway.gateway import CircuitBreaker, FallbackChat, Provider
    from agent_gateway.openai_compat import OpenAICompatChat
    from agent_gateway.tools import ledger_tools

    settings = Settings.from_env()
    client = OpenAICompatChat(settings.ollama_url + "/v1", settings.model, timeout_s=120, name="openai-compat")
    gw = FallbackChat([Provider("openai-compat", client, settings.model, CircuitBreaker(3, 30))])
    result = Agent(gw, ledger_tools(fx.fixture_ledger(), fx.ASHA)).run("What's my balance?")
    assert result.stopped_reason == "answered"
    assert set(result.providers) == {"openai-compat"} and len(result.providers) == 2   # tool call, then answer
    assert "12,374.50" in result.answer
