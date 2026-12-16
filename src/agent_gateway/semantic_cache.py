"""Semantic cache: serve a stored answer when a user asks something they asked before in other words.

    question -> embedding -> nearest stored question OF THIS USER -> similarity >= threshold?
             -> re-run the read-only tool calls the stored answer was built from -> same facts? serve it.

Why each step:
- Embeddings match meaning, not strings: "What's my balance?" ~ "how much money do I have".
- The threshold decides everything: too low serves another question's answer (a wrong hit), too high never hits.
  It is measured, not guessed: hit rate AND wrong-hit rate on labelled paraphrases and near-misses (cache_eval.py).
- Per user, always: the user id comes from authentication and is a hard filter, never part of the similarity.
- Validate on hit: answers about money go stale. Each entry keeps the read-only tool calls it used and their results;
  a hit re-runs them (~10 ms against the ledger, against ~20 s for the model) and is served only if the facts are
  unchanged. Nothing has to remember to invalidate the cache when money moves.
- Never stored: anything that prepared an action (create_dispute) or read an intent's status (it changes when the
  human acts), failed tool calls, and answers that didn't finish.

The store is behind a small interface: an exact in-memory version for tests, pgvector for real use.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from agent_gateway.agent import AgentResult, Step
from agent_gateway.tools import ToolRegistry

# Tools whose results are facts we can re-check cheaply and that have no side effects.
READ_ONLY_TOOLS = frozenset({"get_balance", "list_transactions", "explain_transaction"})
# Fields that change with every call without changing any fact (the ledger stamps balances with the current time).
VOLATILE_KEYS = frozenset({"as_of"})


def facts(value: object) -> object:
    """A tool result without its volatile fields, for comparing two results."""
    if isinstance(value, dict):
        return {k: facts(v) for k, v in value.items() if k not in VOLATILE_KEYS}
    if isinstance(value, list):
        return [facts(v) for v in value]
    return value


def normalise(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))     # both unit length


# ---------------------------------------------------------------- embeddings

class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OllamaEmbedder:
    """Ollama's /api/embed. nomic-embed-text expects a task prefix; questions are compared with questions, so both
    sides get the same one."""

    def __init__(self, base_url: str = "http://127.0.0.1:11434", model: str = "nomic-embed-text",
                 prefix: str = "search_query: ", timeout_s: float = 30.0) -> None:
        self.model, self.prefix = model, prefix
        self._http = httpx.Client(base_url=base_url, timeout=timeout_s)

    def embed(self, texts: list[str]) -> list[list[float]]:
        r = self._http.post("/api/embed", json={"model": self.model, "input": [self.prefix + t for t in texts]})
        r.raise_for_status()
        return [normalise(v) for v in r.json()["embeddings"]]


# ---------------------------------------------------------------- stores

@dataclass
class Entry:
    question: str
    answer: str
    checks: list[dict]          # [{"name", "arguments", "result"}]: the read-only calls the answer was built from
    id: int | None = None


class Store(Protocol):
    def nearest(self, user: str, model: str, vector: list[float]) -> tuple[float, Entry] | None: ...
    def put(self, user: str, model: str, vector: list[float], entry: Entry) -> None: ...
    def delete(self, entry_id: int) -> None: ...


class MemoryStore:
    """Exact nearest neighbour over one user's entries: the reference the pgvector store must agree with."""

    def __init__(self, ttl_s: float = 86_400, clock: Callable[[], float] = time.time) -> None:
        self.ttl_s, self.clock = ttl_s, clock
        self._rows: list[tuple[int, str, str, list[float], Entry, float]] = []
        self._next = 1

    def nearest(self, user, model, vector):
        now = self.clock()
        best = None
        for _, u, m, v, e, created in self._rows:
            if u == user and m == model and now - created <= self.ttl_s:
                s = cosine(vector, v)
                if best is None or s > best[0]:
                    best = (s, e)
        return best

    def put(self, user, model, vector, entry):
        entry.id = self._next
        self._next += 1
        self._rows.append((entry.id, user, model, vector, entry, self.clock()))

    def delete(self, entry_id):
        self._rows = [r for r in self._rows if r[0] != entry_id]


class PgVectorStore:
    """pgvector. An exact scan within one user's rows (btree on user_id), not an approximate HNSW index: each user
    has tens to hundreds of entries, exact is fast and has perfect recall, and an approximate index that filters by
    user AFTER finding neighbours can silently miss a user's own rows. The column is an untyped vector so entries
    from different embedding models can coexist; they are never compared (embed_model is part of the filter)."""

    SCHEMA = """
        CREATE EXTENSION IF NOT EXISTS vector;
        CREATE TABLE IF NOT EXISTS semantic_cache (
            id          bigserial   PRIMARY KEY,
            user_id     text        NOT NULL,
            embed_model text        NOT NULL,
            question    text        NOT NULL,
            embedding   vector      NOT NULL,
            answer      text        NOT NULL,
            checks      jsonb       NOT NULL,
            created_at  timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX IF NOT EXISTS semantic_cache_user ON semantic_cache (user_id, embed_model);
    """

    def __init__(self, dsn: str, ttl_s: float = 86_400) -> None:
        import psycopg  # only needed when the pgvector store is used

        self.ttl_s = ttl_s
        self._conn = psycopg.connect(dsn, autocommit=True)
        self._conn.execute(self.SCHEMA)

    @staticmethod
    def _literal(v: list[float]) -> str:
        return "[" + ",".join(f"{x:.7g}" for x in v) + "]"

    def nearest(self, user, model, vector):
        q = self._literal(vector)
        row = self._conn.execute(
            """SELECT id, question, answer, checks, 1 - (embedding <=> %s::vector) AS similarity
                 FROM semantic_cache
                WHERE user_id = %s AND embed_model = %s AND created_at > now() - make_interval(secs => %s)
                ORDER BY embedding <=> %s::vector
                LIMIT 1""", (q, user, model, self.ttl_s, q)).fetchone()
        if row is None:
            return None
        return float(row[4]), Entry(row[1], row[2], row[3], row[0])

    def put(self, user, model, vector, entry):
        entry.id = self._conn.execute(
            "INSERT INTO semantic_cache (user_id, embed_model, question, embedding, answer, checks)"
            " VALUES (%s, %s, %s, %s::vector, %s, %s::jsonb) RETURNING id",
            (user, model, entry.question, self._literal(vector), entry.answer, json.dumps(entry.checks))).fetchone()[0]

    def delete(self, entry_id):
        self._conn.execute("DELETE FROM semantic_cache WHERE id = %s", (entry_id,))

    def clear_user(self, user: str) -> None:
        self._conn.execute("DELETE FROM semantic_cache WHERE user_id = %s", (user,))


# ---------------------------------------------------------------- the cache

@dataclass
class Lookup:
    hit: bool
    reason: str                 # "hit" | "empty" | "below_threshold" | "stale" | "check_failed"
    similarity: float | None = None
    entry: Entry | None = None
    ms: dict = field(default_factory=dict)      # embed / search / validate timings


def storable_checks(result: AgentResult) -> list[dict] | None:
    """The read-only calls a finished answer was built from, or None if this answer must not be stored."""
    if result.stopped_reason != "answered":
        return None
    checks, pending = [], None
    for s in result.steps:
        if s.kind == "tool_call":
            if s.name not in READ_ONLY_TOOLS:
                return None                         # an action, or an intent's changing status
            pending = s
        elif s.kind == "tool_result" and pending is not None:
            if isinstance(s.data, dict) and s.data.get("error"):
                return None                         # built on a failure: don't make it permanent
            checks.append({"name": pending.name, "arguments": pending.data, "result": s.data})
            pending = None
        elif s.kind == "correction":
            return None                             # the model needed fixing on the way: not a clean answer
    return checks


class SemanticCache:
    def __init__(self, embedder: Embedder, store: Store, tools: ToolRegistry, threshold: float) -> None:
        self.embedder, self.store, self.tools, self.threshold = embedder, store, tools, threshold

    def lookup(self, user: str, question: str) -> tuple[Lookup, list[float]]:
        t0 = time.perf_counter()
        vector = self.embedder.embed([question])[0]
        t1 = time.perf_counter()
        found = self.store.nearest(user, self.embedder.model, vector)
        t2 = time.perf_counter()
        ms = {"embed": (t1 - t0) * 1000, "search": (t2 - t1) * 1000}
        if found is None:
            return Lookup(False, "empty", ms=ms), vector
        similarity, entry = found
        if similarity < self.threshold:
            return Lookup(False, "below_threshold", similarity, entry, ms), vector
        for check in entry.checks:                  # validate on hit: are the facts still the same?
            now = self.tools.run(check["name"], check["arguments"])
            if isinstance(now, dict) and now.get("error"):
                ms["validate"] = (time.perf_counter() - t2) * 1000
                return Lookup(False, "check_failed", similarity, entry, ms), vector
            if facts(now) != facts(check["result"]):
                self.store.delete(entry.id)         # it will be replaced by the fresh answer
                ms["validate"] = (time.perf_counter() - t2) * 1000
                return Lookup(False, "stale", similarity, entry, ms), vector
        ms["validate"] = (time.perf_counter() - t2) * 1000
        return Lookup(True, "hit", similarity, entry, ms), vector

    def remember(self, user: str, question: str, vector: list[float], result: AgentResult) -> bool:
        checks = storable_checks(result)
        if checks is None:
            return False
        self.store.put(user, self.embedder.model, vector, Entry(question, result.answer, checks))
        return True


class CachedAgent:
    """Wraps an agent: a validated hit answers without calling the model; a miss runs the agent and stores the
    answer if it is safe to. `user` is the authenticated account, never anything from the question."""

    def __init__(self, agent, cache: SemanticCache, user: str) -> None:
        self.agent, self.cache, self.user = agent, cache, user
        self.last_lookup: Lookup | None = None

    def run(self, question: str) -> AgentResult:
        lookup, vector = self.cache.lookup(self.user, question)
        self.last_lookup = lookup
        if lookup.hit:
            step = Step("cache_hit", "", {"similarity": round(lookup.similarity, 4),
                                          "cached_question": lookup.entry.question, "ms": lookup.ms})
            return AgentResult(lookup.entry.answer, "cache_hit", [step])
        result = self.agent.run(question)
        self.cache.remember(self.user, question, vector, result)
        return result
