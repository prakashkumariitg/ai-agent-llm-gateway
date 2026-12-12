# AI support agent with an LLM gateway

A customer-support agent that answers questions about payments and can raise disputes on my
[payment ledger](../2-payment-ledger-fraud-detection), but **cannot move money without a human's confirmation**.
Requests go through a hand-written LLM gateway with provider fallback, rate limiting and cost tracking.

> Status: **agent with 3 validated tools** (17 Dec 2026), running locally on Qwen3 4B via Ollama.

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
4. Hard stops: 6 steps, 60 s, or more than 2 corrections → an honest "couldn't complete" answer.

## Tools

| Tool | Arguments | Returns |
|---|---|---|
| `get_balance` | none | available / posted / on-hold amounts in rupees |
| `list_transactions` | `limit` 1–10, `direction` sent/received/all, `status` | rows with id, date, direction, amount, counterparty name, status |
| `explain_transaction` | `transfer_id` (must match `^trf_` + ULID) | plain-language status meaning and the fraud check's reasons |

Tools are **designed for the model, not generated 1:1 from the API**: no account or paging parameters,
small enums and ranges, rupee amounts and names instead of paise and ids.

Every call passes two checks before touching the ledger:
1. **Shape:** JSON-schema validation (types, ranges, enums, id pattern, no extra fields).
2. **Permission:** the data must belong to the signed-in user. Someone else's transfer gets exactly the same
   `not_found` as a missing one, so ids can't be probed (IDOR).

When the model gets a call wrong, it gets an actionable error (`problems` + `hint`) and fixes it on the next
step. The loop also nudges it when it writes a call as text, or repeats a call it already has the result for.
At most 2 corrections per question. Temporary ledger failures (timeouts, 502–504) are retried by code with
backoff and never reach the model.

Small-model behaviour that shaped the design (seen in traces): two calls in one turn where the second was
nonsense, repeating a call, and leaked reasoning text. Hence **one tool call per step**
(like `parallel_tool_calls=false`), repeat nudges and reasoning stripping.

## Eval

`python -m agent_gateway.evals`: 10 hand-written questions against a fixture ledger with known data, graded on
**which tools were called** and **facts in the answer**, not exact wording. Includes traps: someone else's
transaction id, and a request to move money (no tool for it; must refuse).

Results on Qwen3 4B (RTX 4050 laptop, temperature 0), 17 Dec 2026:

| Version | Runs | Pass rate | Failures |
|---|---|---|---|
| Before fixes | 2 | 19/20 | repeated `explain_transaction` call stopped the loop |
| One call per step + repeat nudge | 3 | **30/30** | none |

About 3.7 minutes per run (median 16 s per question); questions needing two tools take 30–50 s.
Even at temperature 0 the model is not fully deterministic, so results are reported as a pass rate over runs.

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
| Ledger tools | `get_balance`, `list_transactions`, `explain_transaction` ✅ 17 Dec; `create_dispute` | 19 Dec |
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
