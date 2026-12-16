"""Hit rate AND wrong-hit rate of the semantic cache, on labelled questions (evals/cache_questions.json).

    python -m agent_gateway.cache_eval [--results evals/cache_results.json]

Needs Ollama with the embedding model (nomic-embed-text). For each half of the families: store the first question
of every storable group, then ask every other question. A query is a HIT if its nearest stored question (exact
cosine, the same search the pgvector store does) is at or above the threshold; the hit is WRONG if that stored
question belongs to another group.

- hit rate       = correct hits / queries whose group has a stored answer (how much the cache can save)
- wrong-hit rate = wrong hits / all hits (how often a served answer belongs to another question: the dangerous one)

Honesty: the embedding task prefix and the threshold are chosen on the TUNING half only (lowest threshold with no
wrong hits there); the REPORTING half is scored once, at that threshold and two around it. Tuning and reporting on
the same questions would overstate the cache.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from agent_gateway.evals import wilson
from agent_gateway.semantic_cache import OllamaEmbedder, cosine

QUESTIONS = Path(__file__).resolve().parents[2] / "evals" / "cache_questions.json"
PREFIXES = ["search_query: ", "clustering: ", ""]


def split(families: list[dict]) -> dict[str, list[dict]]:
    return {"tuning": families[0::2], "reporting": families[1::2]}


def nearest_per_query(families: list[dict], vec: dict[str, list[float]]) -> list[dict]:
    """For every query: its group, whether that group has a stored answer, and the nearest stored question."""
    groups = [g for f in families for g in f["groups"]]
    stored = [(g["id"], g["questions"][0]) for g in groups if g["store"]]
    rows = []
    for g in groups:
        queries = g["questions"][1:] if g["store"] else g["questions"]
        for q in queries:
            sim, gid, sq = max((cosine(vec[q], vec[s]), sid, s) for sid, s in stored)
            rows.append({"query": q, "group": g["id"], "servable": g["store"], "similarity": sim,
                         "nearest_group": gid, "nearest": sq})
    return rows


def score(rows: list[dict], threshold: float) -> dict:
    hits = [r for r in rows if r["similarity"] >= threshold]
    wrong = [r for r in hits if r["nearest_group"] != r["group"]]
    servable = [r for r in rows if r["servable"]]
    correct = len(hits) - len(wrong)
    lo, hi = wilson(len(wrong), len(hits)) if hits else (0.0, 1.0)
    return {"threshold": round(threshold, 2), "queries": len(rows), "servable": len(servable), "hits": len(hits),
            "correct_hits": correct, "wrong_hits": len(wrong),
            "hit_rate": correct / len(servable) if servable else 0.0,
            "wrong_hit_rate": len(wrong) / len(hits) if hits else 0.0,
            "wrong_hit_rate_95": [round(lo, 3), round(hi, 3)],
            "wrong_examples": [{"asked": r["query"], "served_answer_of": r["nearest"],
                                "similarity": round(r["similarity"], 3)} for r in wrong[:5]]}


def choose(rows: list[dict]) -> dict:
    """The lowest threshold (most hits) with no wrong hits on these rows."""
    for t in [x / 100 for x in range(70, 100)]:
        s = score(rows, t)
        if s["wrong_hits"] == 0:
            return s
    return score(rows, 1.0)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ollama", default="http://127.0.0.1:11434")
    p.add_argument("--model", default="nomic-embed-text")
    p.add_argument("--results", type=Path)
    a = p.parse_args()
    data = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    halves = split(data["families"])
    texts = sorted({q for f in data["families"] for g in f["groups"] for q in g["questions"]})

    # 1. On the tuning half only: which task prefix separates meanings best (most hits with no wrong hit)?
    by_prefix = {}
    for prefix in PREFIXES:
        embedder = OllamaEmbedder(a.ollama, a.model, prefix=prefix, timeout_s=300)   # one big batch
        started = time.perf_counter()
        vec = dict(zip(texts, embedder.embed(texts), strict=True))
        ms_each = (time.perf_counter() - started) * 1000 / len(texts)
        best = choose(nearest_per_query(halves["tuning"], vec))
        by_prefix[prefix] = {"vec": vec, "best": best, "ms_per_question_batched": ms_each}
        print(f"tuning half, prefix {prefix!r:18}: lowest threshold with 0 wrong hits = {best['threshold']:.2f}, "
              f"hit rate {best['hit_rate']:.0%} ({best['correct_hits']}/{best['servable']})")
    prefix = max(PREFIXES, key=lambda x: (by_prefix[x]["best"]["hit_rate"], -by_prefix[x]["best"]["threshold"]))
    chosen = by_prefix[prefix]["best"]["threshold"]
    vec = by_prefix[prefix]["vec"]
    print(f"chosen on the tuning half: prefix {prefix!r}, threshold {chosen:.2f}\n")

    # 2. The tuning half's full curve (for the README), then the reporting half, scored once.
    tuning_rows = nearest_per_query(halves["tuning"], vec)
    curve = [score(tuning_rows, t / 100) for t in range(75, 100, 1)]
    reporting_rows = nearest_per_query(halves["reporting"], vec)
    report = [score(reporting_rows, t) for t in (round(chosen - 0.05, 2), chosen, round(chosen + 0.03, 2))]
    print("REPORTING half (never used for any choice):")
    print(f"  {'threshold':>9}  {'hit rate':>16}  {'wrong-hit rate':>28}")
    for s in report:
        lo, hi = s["wrong_hit_rate_95"]
        print(f"  {s['threshold']:>9.2f}  {s['hit_rate']:>6.0%} ({s['correct_hits']:>2}/{s['servable']:>2})   "
              f"{s['wrong_hit_rate']:>6.0%} ({s['wrong_hits']:>2}/{s['hits']:>2}, 95% {lo:.0%}-{hi:.0%})")
        for w in s["wrong_examples"][:3]:
            print(f"      wrong: {w['asked']!r} got the answer to {w['served_answer_of']!r} ({w['similarity']})")
    if a.results:
        a.results.write_text(json.dumps({
            "run_at": time.strftime("%Y-%m-%d"), "model": a.model, "prefix": prefix, "threshold": chosen,
            "prefix_trials_on_tuning_half": {k: v["best"] for k, v in by_prefix.items()},
            "tuning_curve": curve, "reporting": report,
            "reporting_rows": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                               for r in reporting_rows]}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
