# AI support agent with an LLM gateway

A customer-support agent that answers questions about payments and can raise disputes on my
[payment ledger](../2-payment-ledger-fraud-detection), but **cannot move money without a human's confirmation**.
Requests go through a hand-written LLM gateway with provider fallback, rate limiting and cost tracking.

> Status: **setup** (Dec 2026). Results tables will appear here as each milestone lands.

## Planned components

| Component | What it does | Planned |
|---|---|---|
| Agent loop | Hand-written LLM → tool call → result loop | 16 Dec |
| Ledger tools | `get_balance`, `list_transactions`, `explain_transaction`, `create_dispute` | 17–19 Dec |
| Confirmation gate | Server-issued token required for money-moving tools | 19 Dec |
| Gateway | 2-provider fallback, retries, per-user token bucket, cost/latency logs | 24–26 Dec |
| Evals | 50 cases graded on final ledger state, run in CI (200 by Feb) | 28 Dec |
| Semantic cache | pgvector (behind a `VectorIndex` interface) | January |

## Develop

```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
pip install -e ".[dev]"
ruff check . && pytest -q
```

Shared services (Postgres + pgvector, Redis) come from [`../0-dev-platform`](../0-dev-platform).

## Design decisions

Short records of each decision, in my own words, live in [`docs/decisions/`](docs/decisions).
