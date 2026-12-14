"""HTTP client for the ledger API (contracts/ledger-openapi.yaml). Works against the Prism mock or the real ledger.

Temporary failures (timeouts, connection errors, 502/503/504) are retried here with backoff, invisibly to the model.
GETs are always safe to retry. POSTs are retried only with an Idempotency-Key, reused on every attempt, so the
ledger processes them at most once.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable

import httpx

from agent_gateway.telemetry import instrument_http

RETRYABLE_STATUS = {502, 503, 504}


class LedgerError(Exception):
    def __init__(self, status: int, code: str, detail: str = "") -> None:
        super().__init__(f"{status} {code}: {detail}".strip(": "))
        self.status = status
        self.code = code
        self.detail = detail


class LedgerClient:
    def __init__(self, base_url: str, token: str, timeout_s: float = 5.0, retries: int = 2,
                 transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        # instrumented: each request gets a client span and carries traceparent, so the ledger's spans join
        # the agent's trace
        self._http = instrument_http(httpx.Client(base_url=base_url, timeout=timeout_s, transport=transport,
                                                  headers={"Authorization": f"Bearer {token}"}))
        self._retries = retries
        self._sleep = sleep

    def get_balance(self, account_id: str) -> dict:
        return self._get(f"/v1/accounts/{account_id}/balance")

    def get_account(self, account_id: str) -> dict:
        return self._get(f"/v1/accounts/{account_id}")

    def list_transfers(self, account_id: str | None, limit: int = 10, status: str | None = None) -> dict:
        params: dict = {"limit": limit}
        if account_id:
            params["account_id"] = account_id
        if status:
            params["status"] = status
        return self._get("/v1/transfers", params)

    def get_transfer(self, transfer_id: str) -> dict:
        return self._get(f"/v1/transfers/{transfer_id}")

    # ---- action intents: the agent may create, read and cancel; only a human token may confirm ----

    def create_intent(self, intent_type: str, params: dict, idempotency_key: str | None = None) -> dict:
        return self._request("POST", "/v1/action-intents", {"type": intent_type, "params": params},
                             idempotency_key or str(uuid.uuid4()))

    def get_intent(self, intent_id: str) -> dict:
        return self._get(f"/v1/action-intents/{intent_id}")

    def confirm_intent(self, intent_id: str, idempotency_key: str | None = None) -> dict:
        """Needs the intents:confirm scope. The agent's token never has it; the ledger answers 403."""
        return self._request("POST", f"/v1/action-intents/{intent_id}/confirm", None,
                             idempotency_key or str(uuid.uuid4()))

    def cancel_intent(self, intent_id: str, idempotency_key: str | None = None) -> dict:
        return self._request("POST", f"/v1/action-intents/{intent_id}/cancel", None,
                             idempotency_key or str(uuid.uuid4()))

    def get_dispute(self, dispute_id: str) -> dict:
        return self._get(f"/v1/disputes/{dispute_id}")

    def _get(self, path: str, params: dict | None = None) -> dict:
        return self._request("GET", path, None, None, params)

    def _request(self, method: str, path: str, body: dict | None, idempotency_key: str | None,
                 params: dict | None = None) -> dict:
        retryable = method == "GET" or idempotency_key is not None
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else {}
        for attempt in range(self._retries + 1):
            last = attempt == self._retries or not retryable
            try:
                response = self._http.request(method, path, params=params, json=body, headers=headers)
            except httpx.TransportError as e:            # timeouts and connection failures
                if last:
                    raise LedgerError(503, "ledger_unavailable", type(e).__name__) from e
                self._sleep(0.2 * 2 ** attempt)
                continue
            if response.status_code in RETRYABLE_STATUS and not last:
                self._sleep(0.2 * 2 ** attempt)
                continue
            break
        if response.status_code >= 400:
            try:
                problem = response.json()
            except ValueError:
                problem = {}
            raise LedgerError(response.status_code, problem.get("code", "http_error"),
                              problem.get("detail", ""))
        return response.json()
