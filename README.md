# AI support agent with an LLM gateway

A customer-support agent that answers questions about payments and can raise disputes on my
[payment ledger](../2-payment-ledger-fraud-detection), but **cannot move money without a human's confirmation**.
Requests go through a hand-written LLM gateway with provider fallback, rate limiting and cost tracking.

> Status: **agent loop working** (16 Dec 2026), running locally on Qwen3 4B via Ollama.

## Try it

```text
$ python -m agent_gateway "What's my balance?"
model=qwen3:4b  ledger=http://localhost:4010  account=acc_01JF8Q2Z7X3M9K4T6V5B1N0C2D
user: What's my balance?
[  9.0s] model asks for tool: get_balance({})
[  9.0s] tool result:          {"available": "₹4,874.50", "posted": "₹5,000.00", "pending_debits": "₹125.50", ...}
agent: Your current available balance is ₹4,874.50.
(answered, 14.8s)
```

Needs [Ollama](https://ollama.com) with `ollama pull qwen3:4b`, and the ledger API: the Prism mock from
`../0-dev-platform` (`docker compose up -d`) or the real ledger (`LEDGER_URL=http://localhost:8080`).

## How the agent loop works

`src/agent_gateway/agent.py`, about 60 lines, no framework:

1. Send the conversation and the tool schemas to the model.
2. No tool call in the reply → that's the final answer.
3. Otherwise run each requested tool **in our code** (the model only asks), append the result, go to 1.
4. Hard stops: 6 steps, 60 s, or the same call twice in a row → an honest "couldn't complete" answer.

Design choices:
- **The model never chooses the account.** `get_balance` has no account argument; the account comes from the
  signed-in session, so a confused or prompt-injected model can't read someone else's balance.
- **Tool failures are data, not crashes.** Unknown tools, bad arguments and ledger errors come back to the model
  as `{"error": ...}` so it can tell the user instead of inventing numbers.
- **Tools return rupees** (`₹4,874.50`, Indian digit grouping), so the model never does paise arithmetic.
- Qwen3 4B writes its reasoning before `</think>` even with thinking off; the client strips it.
- Temperature 0 for repeatable runs. Tests use a scripted fake model, so CI needs no GPU.

## Planned components

| Component | What it does | Planned |
|---|---|---|
| Agent loop | Hand-written LLM → tool call → result loop | ✅ 16 Dec |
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
AGENT_LIVE=1 pytest -q tests/test_live.py   # end-to-end with real Ollama + Prism
```

Shared services (Postgres + pgvector, Redis) come from [`../0-dev-platform`](../0-dev-platform).

## Design decisions

Short records of each decision, in my own words, live in [`docs/decisions/`](docs/decisions).
