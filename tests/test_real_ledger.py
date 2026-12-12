"""Against the REAL ledger (opt-in):  python scripts/seed_ledger.py, then
LEDGER_REAL=1 LEDGER_URL=http://localhost:8080 AGENT_ACCOUNT_ID=<from the seed> pytest -q tests/test_real_ledger.py

1. Contract check: every response the agent relies on must match the OpenAPI schema in ../0-dev-platform.
   The mock always matched the spec; this checks that the real server does too.
2. The agent's read-only tools work on real data.
"""

import os
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from agent_gateway.config import Settings
from agent_gateway.ledger import LedgerClient
from agent_gateway.tools import ledger_tools

CONTRACT = Path(__file__).resolve().parents[2] / "0-dev-platform" / "contracts" / "ledger-openapi.yaml"

pytestmark = pytest.mark.skipif(os.getenv("LEDGER_REAL") != "1" or not CONTRACT.exists(),
                                reason="set LEDGER_REAL=1 with the real ledger running and seeded")


@pytest.fixture(scope="module")
def schema():
    spec = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    registry = Registry().with_resource("urn:ledger", Resource.from_contents(spec, default_specification=DRAFT202012))

    def check(name: str, instance: dict) -> None:
        validator = Draft202012Validator({"$ref": f"urn:ledger#/components/schemas/{name}"}, registry=registry)
        problems = [f"{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in validator.iter_errors(instance)]
        assert not problems, f"{name} does not match the contract:\n" + "\n".join(problems)

    return check


@pytest.fixture(scope="module")
def settings():
    return Settings.from_env()


@pytest.fixture(scope="module")
def ledger(settings):
    return LedgerClient(settings.ledger_url, settings.ledger_token)


def test_responses_match_the_contract(schema, ledger, settings):
    account = settings.account_id
    schema("Account", ledger.get_account(account))
    schema("Balance", ledger.get_balance(account))
    page = ledger.list_transfers(account, limit=10)
    schema("TransferList", page)
    assert page["data"], "seed the ledger first: python scripts/seed_ledger.py"
    schema("Transfer", ledger.get_transfer(page["data"][0]["id"]))


def test_read_only_tools_work_on_real_data(ledger, settings):
    tools = ledger_tools(ledger, settings.account_id)
    balance = tools.run("get_balance", {})
    assert balance["available"].startswith("₹")
    rows = tools.run("list_transactions", {"limit": 10})["transactions"]
    assert any(r["counterparty"] == "Ravi Kumar" for r in rows)       # names resolved from real accounts
    explained = tools.run("explain_transaction", {"transfer_id": rows[0]["transfer_id"]})
    assert "error" not in explained


def test_someone_elses_transfer_is_not_found_on_the_real_ledger(ledger, settings):
    # A transfer not involving the user: the seed's opening deposit into Ravi's account.
    others = [t for t in ledger.list_transfers(None, limit=100)["data"]
              if settings.account_id not in (t["source_account_id"], t["destination_account_id"])]
    assert others, "expected other users' transfers in the seeded ledger"
    result = ledger_tools(ledger, settings.account_id).run("explain_transaction", {"transfer_id": others[0]["id"]})
    assert result["error"] == "not_found"
