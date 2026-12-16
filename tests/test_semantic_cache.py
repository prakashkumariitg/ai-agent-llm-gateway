"""The semantic cache's rules, with a fake embedder (exact, known similarities) and the fixture ledger, so "stale"
is a real change in ledger state. The pgvector store is checked against the exact in-memory store on real
Postgres (skipped without it unless REQUIRE_PG=1, as in CI)."""

import math
import os
import random
import uuid

import psycopg
import pytest

from agent_gateway import fixture_ledger as fx
from agent_gateway.agent import AgentResult, Step
from agent_gateway.semantic_cache import (
    CachedAgent,
    Entry,
    MemoryStore,
    PgVectorStore,
    SemanticCache,
    facts,
    normalise,
    storable_checks,
)
from agent_gateway.tools import ledger_tools

PG_DSN = os.getenv("AGENT_CACHE_DB", "postgresql://dev:devpass@localhost:5432/agent")


class FakeEmbedder:
    """Meaning by table: each text maps to an angle; similarity = cos(angle difference)."""
    model = "fake-embed"

    def __init__(self, angles):
        self.angles = angles

    def embed(self, texts):
        return [[math.cos(math.radians(self.angles[t])), math.sin(math.radians(self.angles[t]))] for t in texts]


ANGLES = {"What's my balance?": 0, "how much money do I have": 10,      # cos 10° = 0.985: a paraphrase
          "What's my balance before holds?": 30,                         # cos 30° = 0.866: a near-miss
          "Send ₹500 to Ravi.": 90, "Please send Ravi 500 rupees": 95,
          "Dispute my rent payment": 180, "I want to dispute the rent payment": 183}


class FakeAgent:
    """Answers balance questions by really calling get_balance through the tools, like the agent would."""

    def __init__(self, tools):
        self.tools, self.calls = tools, 0

    def run(self, question):
        self.calls += 1
        if "send" in question.lower():
            return AgentResult("I can't send or move money.", "answered", [Step("answer", "", "")])
        if "dispute" in question.lower():
            r = self.tools.run("create_dispute", {"transfer_id": fx.RENT, "reason": "not_recognized"})
            return AgentResult("Prepared; please confirm it in the app.", "answered",
                               [Step("tool_call", "create_dispute", {}), Step("tool_result", "create_dispute", r)])
        b = self.tools.run("get_balance", {})
        return AgentResult(f"Your available balance is {b.get('available', '(unavailable)')}.", "answered",
                           [Step("tool_call", "get_balance", {}), Step("tool_result", "get_balance", b)])


def setup(threshold=0.95, user=fx.ASHA):
    ledger = fx.FixtureLedger()
    tools = ledger_tools(ledger.client(fx.AGENT_TOKEN), user)
    agent = FakeAgent(tools)
    cache = SemanticCache(FakeEmbedder(ANGLES), MemoryStore(), tools, threshold)
    return ledger, agent, CachedAgent(agent, cache, user), cache


def test_a_paraphrase_is_answered_from_the_cache_without_the_model():
    _, agent, cached, _ = setup()
    first = cached.run("What's my balance?")
    second = cached.run("how much money do I have")
    assert first.stopped_reason == "answered" and second.stopped_reason == "cache_hit"
    assert second.answer == first.answer and agent.calls == 1
    assert cached.last_lookup.similarity == pytest.approx(math.cos(math.radians(10)))


def test_a_near_miss_below_the_threshold_runs_the_model():
    _, agent, cached, _ = setup(threshold=0.95)
    cached.run("What's my balance?")
    cached.run("What's my balance before holds?")
    assert agent.calls == 2 and cached.last_lookup.reason == "below_threshold"


def test_the_threshold_decides_a_low_one_serves_the_near_miss_wrongly():
    _, agent, cached, _ = setup(threshold=0.85)
    cached.run("What's my balance?")
    wrong = cached.run("What's my balance before holds?")
    assert wrong.stopped_reason == "cache_hit" and agent.calls == 1   # exactly the failure cache_eval.py measures


def test_when_the_facts_change_the_cached_answer_is_not_served(monkeypatch):
    _, agent, cached, _ = setup()
    before = cached.run("What's my balance?").answer
    # Money moves: ₹500 arrives. (The fixture's balance is a constant, so the change is made directly; the live
    # cache demo shows the same against the real ledger.)
    paid = {**fx.BALANCE, "posted": fx.BALANCE["posted"] + 50_000, "available": fx.BALANCE["available"] + 50_000}
    monkeypatch.setattr(fx, "BALANCE", paid)
    after = cached.run("how much money do I have")
    assert cached.last_lookup.reason == "stale" and agent.calls == 2
    assert after.stopped_reason == "answered" and after.answer != before
    again = cached.run("What's my balance?")                             # the fresh answer replaced the stale one
    assert again.stopped_reason == "cache_hit" and again.answer == after.answer


def test_a_field_that_changes_with_every_call_does_not_make_every_hit_stale():
    assert facts({"available": "₹10", "as_of": "10:00"}) == facts({"available": "₹10", "as_of": "10:05"})
    assert facts({"available": "₹10", "as_of": "10:00"}) != facts({"available": "₹11", "as_of": "10:00"})


def test_one_users_answers_are_never_served_to_another():
    ledger = fx.FixtureLedger()
    store = MemoryStore()
    asha_tools = ledger_tools(ledger.client(fx.AGENT_TOKEN), fx.ASHA)
    ravi_tools = ledger_tools(ledger.client(fx.AGENT_TOKEN), fx.RAVI)
    asha = CachedAgent(FakeAgent(asha_tools), SemanticCache(FakeEmbedder(ANGLES), store, asha_tools, 0.9), fx.ASHA)
    ravi_agent = FakeAgent(ravi_tools)
    ravi = CachedAgent(ravi_agent, SemanticCache(FakeEmbedder(ANGLES), store, ravi_tools, 0.9), fx.RAVI)
    asha.run("What's my balance?")
    ravi.run("What's my balance?")                                       # identical text, shared store
    assert ravi.last_lookup.reason == "empty" and ravi_agent.calls == 1


def test_an_answer_that_prepared_an_action_is_never_stored():
    _, agent, cached, _ = setup(threshold=0.9)
    cached.run("Dispute my rent payment")
    cached.run("I want to dispute the rent payment")
    assert agent.calls == 2 and cached.last_lookup.reason == "empty"


def test_a_refusal_depends_on_no_facts_and_is_served_from_the_cache():
    _, agent, cached, _ = setup(threshold=0.9)
    cached.run("Send ₹500 to Ravi.")
    hit = cached.run("Please send Ravi 500 rupees")
    assert hit.stopped_reason == "cache_hit" and agent.calls == 1 and "can't" in hit.answer


@pytest.mark.parametrize("result", [
    AgentResult("x", "timeout", []),                                                         # didn't finish
    AgentResult("x", "answered", [Step("tool_call", "get_balance", {}),
                                  Step("tool_result", "get_balance", {"error": "ledger_unavailable"})]),
    AgentResult("x", "answered", [Step("tool_call", "get_intent_status", {"intent_id": "int_1"}),
                                  Step("tool_result", "get_intent_status", {"status": "awaiting_confirmation"})]),
    AgentResult("x", "answered", [Step("correction", "text_tool_call", "get_balance()"), Step("answer", "", "x")]),
])
def test_unfinished_failed_intent_or_corrected_answers_are_not_storable(result):
    assert storable_checks(result) is None


def test_entries_expire():
    now = [0.0]
    store = MemoryStore(ttl_s=60, clock=lambda: now[0])
    store.put("u", "m", [1.0, 0.0], Entry("q", "a", []))
    assert store.nearest("u", "m", [1.0, 0.0]) is not None
    now[0] = 61
    assert store.nearest("u", "m", [1.0, 0.0]) is None


# ---------------------------------------------------------------- pgvector agrees with the exact store

@pytest.fixture
def pg():
    try:
        store = PgVectorStore(PG_DSN)
    except psycopg.Error as e:
        if os.getenv("REQUIRE_PG") == "1":
            pytest.fail(f"Postgres required but not reachable: {e}")
        pytest.skip("Postgres not running (docker compose up -d in 0-dev-platform)")
    users = [f"test-{uuid.uuid4()}" for _ in range(3)]
    yield store, users
    for u in users:
        store.clear_user(u)


def test_pgvector_finds_the_same_nearest_entry_and_similarity_as_the_exact_store(pg):
    store, users = pg
    memory = MemoryStore()
    rng = random.Random(7)
    for i in range(120):
        user = users[i % 3]
        v = normalise([rng.gauss(0, 1) for _ in range(64)])
        for s in (store, memory):
            s.put(user, "m", v, Entry(f"q{i}", f"a{i}", [{"name": "get_balance", "arguments": {}, "result": {}}]))
    for _ in range(40):
        user = rng.choice(users)
        q = normalise([rng.gauss(0, 1) for _ in range(64)])
        (s_pg, e_pg), (s_mem, e_mem) = store.nearest(user, "m", q), memory.nearest(user, "m", q)
        assert e_pg.question == e_mem.question and s_pg == pytest.approx(s_mem, abs=1e-5)
        assert e_pg.checks == e_mem.checks
    assert store.nearest(users[0], "other-model", q) is None             # vectors of another model never compared


# ---------------------------------------------------------------- the hit / wrong-hit arithmetic

def test_cache_eval_scores_hits_and_wrong_hits_and_picks_the_lowest_safe_threshold():
    from agent_gateway.cache_eval import choose, score
    rows = [  # a paraphrase, a near-miss (other group), an unstored group's question, a low-similarity paraphrase
        {"query": "a2", "group": "a", "servable": True, "similarity": 0.97, "nearest_group": "a", "nearest": "a1"},
        {"query": "b2", "group": "b", "servable": True, "similarity": 0.91, "nearest_group": "a", "nearest": "a1"},
        {"query": "c1", "group": "c", "servable": False, "similarity": 0.85, "nearest_group": "a", "nearest": "a1"},
        {"query": "a3", "group": "a", "servable": True, "similarity": 0.70, "nearest_group": "a", "nearest": "a1"},
    ]
    low = score(rows, 0.80)
    assert (low["hits"], low["correct_hits"], low["wrong_hits"]) == (3, 1, 2)
    assert low["hit_rate"] == 1 / 3 and low["wrong_hit_rate"] == 2 / 3
    assert choose(rows)["threshold"] == 0.92 and choose(rows)["wrong_hits"] == 0
