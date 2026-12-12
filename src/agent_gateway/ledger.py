"""HTTP client for the ledger API (contracts/ledger-openapi.yaml). Works against the Prism mock or the real ledger.

Temporary failures (timeouts, connection errors, 502/503/504) are retried here with backoff, invisibly to the model.
Only GETs are retried automatically: they are safe to repeat. (POSTs will rely on Idempotency-Keys.)
"""

from __future__ import annotations

import time
from collections.abc import Callable

import httpx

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
        self._http = httpx.Client(base_url=base_url, timeout=timeout_s, transport=transport,
                                  headers={"Authorization": f"Bearer {token}"})
        self._retries = retries
        self._sleep = sleep

    def get_balance(self, account_id: str) -> dict:
        return self._get(f"/v1/accounts/{account_id}/balance")

    def get_account(self, account_id: str) -> dict:
        return self._get(f"/v1/accounts/{account_id}")

    def list_transfers(self, account_id: str, limit: int = 10, status: str | None = None) -> dict:
        params: dict = {"account_id": account_id, "limit": limit}
        if status:
            params["status"] = status
        return self._get("/v1/transfers", params)

    def get_transfer(self, transfer_id: str) -> dict:
        return self._get(f"/v1/transfers/{transfer_id}")

    def _get(self, path: str, params: dict | None = None) -> dict:
        for attempt in range(self._retries + 1):
            last = attempt == self._retries
            try:
                response = self._http.get(path, params=params)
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
