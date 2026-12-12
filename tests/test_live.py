"""End-to-end against real Ollama + the Prism mock. Skipped unless AGENT_LIVE=1 (needs a GPU and the stack)."""

import os

import pytest

from agent_gateway.cli import build_agent, real_ledger
from agent_gateway.config import Settings

pytestmark = pytest.mark.skipif(os.getenv("AGENT_LIVE") != "1", reason="set AGENT_LIVE=1 to run")


def test_whats_my_balance_live():
    settings = Settings.from_env()
    result = build_agent(settings, real_ledger(settings)).run("What's my balance?")
    assert result.stopped_reason == "answered"
    assert [s.name for s in result.steps if s.kind == "tool_call"] == ["get_balance"]
    assert "4,874.50" in result.answer          # Prism's example: available 487450 paise
