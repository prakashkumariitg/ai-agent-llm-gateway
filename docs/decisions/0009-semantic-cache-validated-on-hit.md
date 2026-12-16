# 0009: Semantic cache in pgvector, validated on every hit, measured by wrong-hit rate

Date: 16 Dec 2026 (planned for week 3 of January, 18-24 Jan) · Status: accepted

## Context

A model answer costs ~12-20 s on the laptop. A semantic cache serves a stored answer when a question means the same
as one asked before, matched by embedding similarity. Two dangers specific to this agent: answers are about one
person's money and go stale when money moves; and a wrong hit (another question's answer) states something false
with confidence, which is worse than a slow answer.

## Decision

- **Embeddings:** `nomic-embed-text` via Ollama's `/api/embed`, unit-normalised; cosine similarity.
- **Per user, always:** the authenticated account is a hard filter, never part of the similarity.
- **Validate on hit:** each entry stores the read-only tool calls its answer was built from and their results. A hit
  re-runs them (1 ms on the fixture, ~10 ms on the ledger) and is served only if the facts are unchanged, ignoring
  fields that change on every call without changing a fact (`as_of`). Changed → treated as a miss, entry replaced.
  Nothing has to remember to invalidate the cache when money moves.
- **Never stored:** answers that prepared an action (`create_dispute`), read an intent's status, used a failed tool
  call, needed a correction, or didn't finish. Refusals depend on no facts and are stored.
- **pgvector, exact scan within one user's rows** (btree on `user_id, embed_model`), not HNSW: tens to hundreds of
  rows per user, perfect recall, and no filtered-ANN false misses. Untyped `vector` column with the embedding model
  in the filter, so vectors of different models are never compared. 24 h time-to-live bounds growth.
- **Threshold 0.94**, chosen by measurement (below).

## Measurement (`python -m agent_gateway.cache_eval`, `evals/cache_questions.json`)

130 hand-written questions in 40 groups (a group = questions whose answers are interchangeable) and 16 families
of near-miss siblings (why vs when a hold ends; to vs from Ravi; balance vs posted balance vs money on hold;
"how much did I send" vs "send"). Alternate families form a tuning half and a reporting half. On the tuning half
only: the task prefix (`search_query:` beat `clustering:` and none) and the threshold (lowest with no wrong hits).

| Half | Threshold | Hit rate | Wrong-hit rate |
|---|---|---|---|
| tuning | 0.80 | 33% (16/49) | **38% (10/26)** |
| tuning | 0.88 | 14% (7/49) | 30% (3/10) |
| tuning | 0.94 (chosen) | 2% (1/49) | 0% (0/1) |
| **reporting** | 0.89 | 23% (7/30) | 0% (0/7; 95% interval 0-35%) |
| **reporting** | **0.94** | **10% (3/30)** | **0% (0/3; 0-56%)** |
| **reporting** | 0.97 | 7% (2/30) | 0% (0/2; 0-66%) |

- Embeddings capture topic, not direction or intent: "Has Ravi paid me recently?" scored **0.932** against "Did I
  pay Ravi anything recently?"; true paraphrases such as "How much money do I have?" vs "What's my balance?"
  scored ~0.63-0.76. So a safe threshold leaves few paraphrase hits.
- Exact and near-exact repeats (the commonest real case: asking for the balance again) score ~1.0 and hit at any
  threshold; this set deliberately excludes them.
- Live (fixture ledger, real model, pgvector): miss 18.0 s; hit 86 ms of cache work (embed 80, search 5, re-check
  1); the paraphrase above was a correct miss at 0.633.

## Consequences

- The cache is safe by construction (validated, per user, no actions) and cheap per hit, but with this embedding
  model it mostly helps repeated questions, not paraphrases. Honest headline: "10% of held-out paraphrases, 0 wrong
  hits", not "a semantic cache".
- Next, each measured on the same split: a stronger embedding model; a guard on direction and amounts; a larger
  labelled set (the wrong-hit intervals above are wide because there are few hits).
- Found on the way: on Windows, `localhost` tries IPv6 first and Ollama listens on IPv4 only, so every new
  connection cost ~2 s (first embed 2,149 ms vs 84 ms on `127.0.0.1`). It also added ~2 s to the first model call
  of every CLI run. Defaults now use `127.0.0.1`.
- The 50-case agent eval runs without the cache: each case must exercise the agent itself.
