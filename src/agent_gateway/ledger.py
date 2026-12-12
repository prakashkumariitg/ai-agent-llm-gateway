"""HTTP client for the ledger API (contracts/ledger-openapi.yaml). Works against the Prism mock or the real ledger."""

from __future__ import annotations

import httpx


class LedgerError(Exception):
    def __init__(self, status: int, code: str, detail: str = "") -> None:
        super().__init__(f"{status} {code}: {detail}".strip(": "))
        self.status = status
        self.code = code
        self.detail = detail


class LedgerClient:
    def __init__(self, base_url: str, token: str, timeout_s: float = 5.0,
                 transport: httpx.BaseTransport | None = None) -> None:
        self._http = httpx.Client(base_url=base_url, timeout=timeout_s, transport=transport,
                                  headers={"Authorization": f"Bearer {token}"})

    def get_balance(self, account_id: str) -> dict:
        return self._get(f"/v1/accounts/{account_id}/balance")

    def _get(self, path: str) -> dict:
        response = self._http.get(path)
        if response.status_code >= 400:
            try:
                problem = response.json()
            except ValueError:
                problem = {}
            raise LedgerError(response.status_code, problem.get("code", "http_error"),
                              problem.get("detail", ""))
        return response.json()
