"""Settings, overridable with environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    ollama_url: str = "http://127.0.0.1:11434"     # not localhost: on Windows it tries IPv6 first, +2 s each time
    model: str = "qwen3:4b"
    # Default: the Prism mock of the contract (0-dev-platform). The real ledger: LEDGER_URL=http://localhost:8080.
    ledger_url: str = "http://localhost:4010"
    ledger_token: str = "dev-agent-token"           # the agent's credential: intents:create, never intents:confirm
    human_token: str = "dev-human-token"            # the user's app credential, used OUTSIDE the AI to confirm
    # The signed-in user's account. It comes from authentication, never from the model.
    account_id: str = "acc_01JF8Q2Z7X3M9K4T6V5B1N0C2D"

    @classmethod
    def from_env(cls) -> Settings:
        d = cls()
        return cls(
            ollama_url=os.getenv("OLLAMA_URL", d.ollama_url),
            model=os.getenv("AGENT_MODEL", d.model),
            ledger_url=os.getenv("LEDGER_URL", d.ledger_url),
            ledger_token=os.getenv("LEDGER_TOKEN", d.ledger_token),
            human_token=os.getenv("HUMAN_TOKEN", d.human_token),
            account_id=os.getenv("AGENT_ACCOUNT_ID", d.account_id),
        )
