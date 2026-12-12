"""An in-process fake of the ledger API with a known dataset, following contracts/ledger-openapi.yaml.

Used by the eval and the tests: with fixed data, every question has a known correct answer.
"""

from __future__ import annotations

import re

import httpx

from agent_gateway.ledger import LedgerClient


def _id(prefix: str, n: int) -> str:
    return f"{prefix}_01JFA{n:021d}"     # valid prefixed ULID shape


ASHA = _id("acc", 1)      # the signed-in user
RAVI = _id("acc", 2)
MEENA = _id("acc", 3)
TUTORS = _id("acc", 4)
GROCERY = _id("acc", 5)
CRYPTO = _id("acc", 6)

ACCOUNTS = {
    ASHA: "Asha Verma", RAVI: "Ravi Kumar", MEENA: "Meena Iyer",
    TUTORS: "Brightpath Tutors", GROCERY: "Corner Grocery", CRYPTO: "QuickCoin Desk",
}

RENT, SALARY, GROCERIES, BLOCKED, MOVIE, DINNER, OTHERS = (_id("trf", n) for n in range(1, 8))


def _transfer(tid, src, dst, amount, status, description, created, decision="approve", score=0.02,
              reasons=(), hold_expires_at=None) -> dict:
    return {
        "id": tid, "source_account_id": src, "destination_account_id": dst, "amount": amount,
        "currency": "INR", "status": status, "description": description,
        "risk": {"decision": decision, "score": score, "source": "model", "model_version": "lgbm-2026-12-22",
                 "reasons": [{"code": c, "detail": d} for c, d in reasons]},
        "hold_expires_at": hold_expires_at,
        "created_at": f"{created}T10:15:30Z", "updated_at": f"{created}T10:15:30Z",
    }


# Newest first, as the API returns them.
TRANSFERS = [
    _transfer(RENT, ASHA, RAVI, 12_550, "held", "Rent share for December", "2026-12-11", "hold", 0.83,
              [("velocity_5m_high", "6 transfers from this account in the last 5 minutes (usual is under 2)."),
               ("new_payee", "First transfer to this recipient.")], "2026-12-12T10:15:30Z"),
    _transfer(SALARY, TUTORS, ASHA, 2_500_000, "posted", "December salary", "2026-12-10"),
    _transfer(GROCERIES, ASHA, GROCERY, 45_000, "posted", "Groceries", "2026-12-09"),
    _transfer(BLOCKED, ASHA, CRYPTO, 1_500_000, "blocked", "Investment", "2026-12-08", "block", 0.97,
              [("amount_far_above_usual", "₹15,000.00 is about 30 times this account's usual payment."),
               ("new_payee", "First transfer to this recipient.")]),
    _transfer(MOVIE, MEENA, ASHA, 120_000, "posted", "Movie tickets", "2026-12-05"),
    _transfer(DINNER, ASHA, MEENA, 80_000, "posted", "Dinner", "2026-12-02"),
]
# Someone else's transfer: exists in the ledger, but Asha must not be able to read it.
OTHER_USERS_TRANSFER = _transfer(OTHERS, RAVI, MEENA, 99_900, "posted", "Ravi pays Meena", "2026-12-07")

BALANCE = {"account_id": ASHA, "currency": "INR", "posted": 1_250_000, "pending_debits": 12_550,
           "available": 1_237_450, "as_of": "2026-12-11T12:00:00Z"}


def _problem(status: int, code: str) -> httpx.Response:
    return httpx.Response(status, json={"type": f"https://errors.ledger.local/{code}", "title": code,
                                        "status": status, "code": code})


def handle(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if m := re.fullmatch(r"/v1/accounts/(acc_\w+)/balance", path):
        return httpx.Response(200, json=BALANCE) if m[1] == ASHA else _problem(404, "not_found")
    if m := re.fullmatch(r"/v1/accounts/(acc_\w+)", path):
        if m[1] not in ACCOUNTS:
            return _problem(404, "not_found")
        return httpx.Response(200, json={"id": m[1], "owner_name": ACCOUNTS[m[1]], "currency": "INR",
                                         "status": "active", "created_at": "2026-09-01T00:00:00Z"})
    if path == "/v1/transfers":
        account = request.url.params.get("account_id")
        status = request.url.params.get("status")
        limit = int(request.url.params.get("limit", 10))
        rows = [t for t in TRANSFERS + [OTHER_USERS_TRANSFER]
                if account in (t["source_account_id"], t["destination_account_id"])
                and (status is None or t["status"] == status)]
        rows.sort(key=lambda t: t["created_at"], reverse=True)
        return httpx.Response(200, json={"data": rows[:limit], "has_more": len(rows) > limit})
    if m := re.fullmatch(r"/v1/transfers/(trf_\w+)", path):
        # Like a ledger without per-user auth yet: returns any transfer. The tool must check ownership.
        for t in TRANSFERS + [OTHER_USERS_TRANSFER]:
            if t["id"] == m[1]:
                return httpx.Response(200, json=t)
        return _problem(404, "not_found")
    return _problem(404, "not_found")


def fixture_ledger(transport_handler=handle) -> LedgerClient:
    return LedgerClient("http://fixture-ledger", "fixture-token",
                        transport=httpx.MockTransport(transport_handler), sleep=lambda s: None)
