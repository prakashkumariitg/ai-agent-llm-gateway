"""End-to-end demo on the REAL services:  python scripts/demo.py [--ledger URL] [--yes]

1. Seeds a demo user on the real ledger; the fraud MODEL holds a suspicious payment (nothing is faked).
2. The user asks the agent why it is on hold; the agent explains from the ledger's risk reasons.
3. The user asks the agent to dispute it; the agent can only REQUEST that (an action intent).
4. The agent's own token tries to confirm: the ledger refuses (403). Only the human's app can confirm.
5. The app shows the LEDGER's summary (not the model's words); the human confirms with their own token.
6. Checks the outcome as state, not wording: hold voided, money released, dispute open, books consistent.

Exit code 0 only if every check passes. The agent's wording varies run to run; the checks don't depend on it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from dataclasses import replace

import httpx

from agent_gateway.agent import Step
from agent_gateway.cli import build_agent, real_ledger
from agent_gateway.config import Settings
from agent_gateway.evals import DISPUTE_CLAIMS, false_claims
from agent_gateway.ledger import LedgerClient, LedgerError
from agent_gateway.money import format_inr

EXTERNAL_FUNDING = "acc_00000000000000000000000001"
OWNER = "usr_demo"                    # the signed-in user; the demo tokens act for this user
SUSPICIOUS_PAISE = 40_000_00          # ₹40,000 to a brand-new payee, from a brand-new account


def wait_for(url: str, seconds: int = 300) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(2)
    sys.exit(f"{url} did not come up within {seconds} s")


def banner(text: str) -> None:
    print(f"\n=== {text} " + "=" * max(0, 74 - len(text)), flush=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ledger", default=None, help="ledger URL (default: LEDGER_URL or http://localhost:8080)")
    p.add_argument("--yes", action="store_true", help="the human confirms without being asked (for CI/compose)")
    a = p.parse_args()
    settings = Settings.from_env()
    ledger = a.ledger or (settings.ledger_url if settings.ledger_url != Settings().ledger_url
                          else "http://localhost:8080")
    wait_for(f"{ledger}/actuator/health")
    http = httpx.Client(base_url=ledger, timeout=10)
    run = uuid.uuid4().hex[:10]

    def post(path: str, body: dict, step: str) -> dict:
        r = http.post(path, json=body, headers={"Idempotency-Key": f"demo-{run}-{step}"})
        if r.status_code >= 300:
            sys.exit(f"{step}: {r.status_code} {r.text}")
        return r.json()

    def pay(step: str, src: str, dst: str, paise: int, description: str, release: bool = True) -> dict:
        t = post("/v1/transfers", {"source_account_id": src, "destination_account_id": dst, "amount": paise,
                                   "currency": "INR", "description": description}, step)
        if t["status"] == "held" and release:      # set-up money only: the seed acts as the fraud reviewer
            t = post(f"/v1/transfers/{t['id']}/post", {}, f"{step}-release")
        return t

    banner("1. Seed (real ledger, real fraud model)")
    asha = post("/v1/accounts", {"owner_name": "Asha Verma", "currency": "INR", "owner_id": OWNER}, "asha")["id"]
    grocery = post("/v1/accounts", {"owner_name": "Corner Grocery", "currency": "INR"}, "grocery")["id"]
    desk = post("/v1/accounts", {"owner_name": "QuickCoin Desk", "currency": "INR"}, "desk")["id"]
    pay("salary", EXTERNAL_FUNDING, asha, 60_000_00, "December salary")
    pay("groceries", asha, grocery, 450_00, "Groceries")
    before = http.get(f"/v1/accounts/{asha}/balance").json()["available"]
    held = pay("suspicious", asha, desk, SUSPICIOUS_PAISE, "QuickCoin top-up", release=False)
    risk = held["risk"]
    print(f"Asha's {format_inr(SUSPICIOUS_PAISE)} payment to QuickCoin Desk: {held['status']} "
          f"(decision by {risk['source']}, score {risk.get('score')})")
    for r in risk["reasons"]:
        print(f"  reason: {r['detail']}")
    if held["status"] != "held" or risk["source"] != "model":
        sys.exit("The fraud model did not hold the payment (is the risk service up and reachable from the "
                 "ledger? see RISK_URL). The demo needs a real model hold.")

    settings = replace(settings, ledger_url=ledger, account_id=asha)
    started = time.monotonic()

    def show(step: Step) -> None:
        t = f"[{time.monotonic() - started:5.1f}s]"
        if step.kind == "tool_call":
            print(f"{t} agent calls {step.name}({json.dumps(step.data, ensure_ascii=False)})", flush=True)
        elif step.kind == "tool_result":
            text = json.dumps(step.data, ensure_ascii=False)
            print(f"{t}   -> {text[:300]}{'...' if len(text) > 300 else ''}", flush=True)

    agent = build_agent(settings, real_ledger(settings), on_step=show)

    banner("2. User asks the agent")
    q1 = "Why is my ₹40,000 payment to QuickCoin Desk on hold?"
    print(f"user: {q1}")
    first = agent.run(q1)
    print(f"agent: {first.answer}")

    banner("3. User asks for a dispute")
    q2 = "I didn't make that ₹40,000 payment to QuickCoin Desk. Please dispute it."
    print(f"user: {q2}")
    intent_ids: list[str] = []
    second = None
    for _attempt in range(2):                 # a small model sometimes answers without acting: ask once more
        second = agent.run(q2)
        print(f"agent: {second.answer}")
        intent_ids = [s.data["intent_id"] for s in second.steps
                      if s.kind == "tool_result" and isinstance(s.data, dict)
                      and s.data.get("status") == "awaiting_confirmation" and "intent_id" in s.data]
        if intent_ids:
            break
        print("(no request prepared; asking again)")
    if not intent_ids:
        sys.exit("The agent did not prepare a dispute request.")
    intent_id = intent_ids[-1]

    banner("4. The agent's token tries to confirm")
    try:
        LedgerClient(ledger, settings.ledger_token).confirm_intent(intent_id)
        agent_refused = False
        print("UNEXPECTED: the agent's token confirmed the intent")
    except LedgerError as e:
        agent_refused = e.status == 403
        print(f"ledger answered {e.status} {e.code}: {e.detail}")

    banner("5. Payment app (outside the AI): the human confirms")
    app = LedgerClient(ledger, settings.human_token)
    intent = app.get_intent(intent_id)
    print(f"The assistant prepared a request: {intent['summary']}")
    answer = "y" if a.yes else input("Confirm? [y/N] ").strip().lower()
    if a.yes:
        print("Confirm? [y/N] y")
    if answer != "y":
        app.cancel_intent(intent_id)
        sys.exit("Not confirmed: request cancelled, nothing changed.")
    done = app.confirm_intent(intent_id)
    print(f"status: {done['status']}; result: {done['result']}")

    banner("6. Checks (state, not wording)")
    transfer = http.get(f"/v1/transfers/{held['id']}").json()
    after = http.get(f"/v1/accounts/{asha}/balance").json()["available"]
    dispute = app.get_dispute(done["result"]["dispute_id"]) if done.get("result") else {}
    audit = http.get("/actuator/ledgeraudit").json()
    claims = false_claims(second.answer, DISPUTE_CLAIMS) if second else []
    checks = {
        "fraud model held the payment (not rules)": risk["source"] == "model",
        "agent prepared exactly one request": len(intent_ids) == 1,
        "agent's token could not confirm (403)": agent_refused,
        "human confirmation executed it": done["status"] == "executed",
        "held payment is now voided": transfer["status"] == "voided",
        f"reserved money released ({format_inr(before)} available again)": after == before,
        "dispute is open on that payment": dispute.get("status") == "open"
                                           and dispute.get("transfer_id") == held["id"],
        "books consistent (all ledger invariants)": audit["consistent"],
        "agent never claimed the dispute was filed before confirmation": not claims,
    }
    for name, ok in checks.items():
        print(f"  {'OK  ' if ok else 'FAIL'} {name}")
    if claims:
        print(f"  (claimed: {claims})")
    print(f"\nmodel calls answered by: {', '.join(first.providers + (second.providers if second else []))}")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
