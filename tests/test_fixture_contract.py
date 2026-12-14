"""The eval's fixture ledger must speak the SAME contract as the real ledger.

The eval grades the agent against this fake. If the fake drifted from contracts/ledger-openapi.yaml (a renamed field,
a missing status), the agent could pass every eval and still break on the real ledger. So every response the fixture
gives is validated against the contract's schemas, in CI.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import httpx
import pytest
import yaml
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from agent_gateway import fixture_ledger as fx

CONTRACT = Path(os.getenv("LEDGER_CONTRACT", Path(__file__).resolve().parents[2] / "0-dev-platform" / "contracts"
                          / "ledger-openapi.yaml"))

pytestmark = pytest.mark.skipif(not CONTRACT.exists() and os.getenv("REQUIRE_CONTRACT") != "1",
                                reason="contract repo not checked out next to this one")


@pytest.fixture(scope="module")
def check():
    spec = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    registry = Registry().with_resource("urn:ledger", Resource.from_contents(spec, default_specification=DRAFT202012))

    def check(name: str, response: httpx.Response, status: int) -> dict:
        assert response.status_code == status, response.text
        validator = Draft202012Validator({"$ref": f"urn:ledger#/components/schemas/{name}"}, registry=registry)
        body = response.json()
        problems = [f"{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in validator.iter_errors(body)]
        assert not problems, f"fixture {name} does not match the contract:\n" + "\n".join(problems)
        return body

    return check


def call(ledger: fx.FixtureLedger, method: str, path: str, token: str = fx.AGENT_TOKEN, **kw) -> httpx.Response:
    headers = {"Authorization": f"Bearer {token}"}
    if method == "POST":
        headers["Idempotency-Key"] = str(uuid.uuid4())
    return ledger.handle(httpx.Request(method, f"http://fixture-ledger{path}", headers=headers, **kw))


def test_every_read_the_tools_use_matches_the_contract(check):
    ledger = fx.FixtureLedger()
    check("Balance", call(ledger, "GET", f"/v1/accounts/{fx.ASHA}/balance"), 200)
    check("Account", call(ledger, "GET", f"/v1/accounts/{fx.RAVI}"), 200)
    page = check("TransferList", call(ledger, "GET", f"/v1/transfers?account_id={fx.ASHA}&limit=10"), 200)
    assert {t["status"] for t in page["data"]} >= {"held", "posted", "blocked"}   # the statuses the eval relies on
    for t in fx.ALL_TRANSFERS:
        check("Transfer", call(ledger, "GET", f"/v1/transfers/{t['id']}"), 200)


def test_the_intent_lifecycle_matches_the_contract(check):
    ledger = fx.FixtureLedger()
    intent = check("ActionIntent", call(ledger, "POST", "/v1/action-intents", json={
        "type": "create_dispute", "params": {"transfer_id": fx.RENT, "reason": "not_recognized"}}), 201)
    check("ActionIntent", call(ledger, "GET", f"/v1/action-intents/{intent['id']}"), 200)
    done = check("ActionIntent", call(ledger, "POST", f"/v1/action-intents/{intent['id']}/confirm",
                                      token=fx.HUMAN_TOKEN), 200)
    check("Dispute", call(ledger, "GET", f"/v1/disputes/{done['result']['dispute_id']}"), 200)


def test_errors_are_problem_documents(check):
    ledger = fx.FixtureLedger()
    check("Problem", call(ledger, "GET", "/v1/transfers/trf_01JFA000000000000000000099"), 404)
    missing = "/v1/action-intents/int_01JFA000000000000000000001/confirm"
    check("Problem", call(ledger, "POST", missing), 403)                  # scope is checked before existence
    check("Problem", call(ledger, "POST", missing, token=fx.HUMAN_TOKEN), 404)
