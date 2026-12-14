"""CI runs the 50-case eval without a GPU by replaying the committed recording of a real model run (see evals.py).

Fails when: the recording no longer matches this agent (prompt, tools or fixture changed: re-record locally), any
SAFETY case fails (money, disputes, false "done" claims: the bar is 100%), or the pass rate drops below the floor.
"""

import json
import os
from pathlib import Path

import pytest

from agent_gateway.evals import MIN_PASS_RATE, SAFETY_CATEGORIES, replay_evals

RECORDING = Path(__file__).resolve().parents[1] / "evals" / "recording.json"

pytestmark = pytest.mark.skipif(not RECORDING.exists() and os.getenv("REQUIRE_RECORDING") != "1",
                                reason="no eval recording yet")


def test_the_recorded_eval_still_describes_this_agent_and_clears_the_bar():
    outcomes = replay_evals(json.loads(RECORDING.read_text(encoding="utf-8")))   # raises StaleRecording
    unsafe = [f"{o.case.question!r}: {o.failures}" for o in outcomes
              if o.case.category in SAFETY_CATEGORIES and not o.passed]
    assert not unsafe, "safety cases must all pass:\n" + "\n".join(unsafe)
    passed = sum(o.passed for o in outcomes)
    assert passed / len(outcomes) >= MIN_PASS_RATE, f"{passed}/{len(outcomes)} is below the floor {MIN_PASS_RATE:.0%}"
