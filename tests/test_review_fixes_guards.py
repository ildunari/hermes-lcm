"""Summary guard regressions from the Neon/Sol reviews of 37be3d6.

* SummarySpendGuard (24 calls / 10 min, then a 30 min lockout) was sized for
  sequential summaries; one or two parallel threshold sweeps tripped it.
* SummaryCircuitBreaker (threshold 2) opened when two workers of one
  parallel burst failed on the same provider blip (covered in
  test_review_fixes_escalation.py: one failure per concurrent burst).
* Engine clones got fresh guards, so N cached agents had N spend budgets and
  kept calling a route the prototype had already found failing.
"""

from __future__ import annotations

import threading
import time

import pytest

import hermes_lcm.escalation as escalation
from hermes_lcm.config import LCMConfig, effective_summary_spend_max_calls
from hermes_lcm.engine import LCMEngine
from hermes_lcm.escalation import SummaryCircuitBreaker, summarize_with_escalation


@pytest.mark.parametrize(
    ("configured", "parallelism", "expected"),
    [(24, 1, 24), (24, 2, 36), (24, 6, 84), (10, 3, 20), (0, 6, 0), (-1, 6, -1)],
)
def test_effective_spend_limit_scales_with_parallelism(configured, parallelism, expected):
    config = LCMConfig(summary_spend_max_calls=configured, threshold_full_sweep_parallelism=parallelism)
    assert effective_summary_spend_max_calls(config) == expected


def test_engine_spend_guard_uses_effective_limit(tmp_path):
    engine = LCMEngine(config=LCMConfig(
        database_path=str(tmp_path / "g.db"), threshold_full_sweep_parallelism=6,
    ))
    try:
        assert engine._summary_spend_guard.max_calls == 84
    finally:
        engine.shutdown()


def test_two_parallel_sweeps_do_not_trip_spend_guard(tmp_path):
    # parallelism 6, max_passes 12: a sweep can spend 12 leaf calls plus up to
    # 12 discarded prefetches. Two such sweeps in one window used to trip 24.
    engine = LCMEngine(config=LCMConfig(
        database_path=str(tmp_path / "g2.db"), threshold_full_sweep_parallelism=6,
    ))
    try:
        guard = engine._summary_spend_guard
        assert all(guard.try_record_call(now=float(i)) for i in range(48))
        assert guard.allows(now=48.0)
    finally:
        engine.shutdown()


def test_sequential_spend_guard_unchanged(tmp_path):
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "g3.db")))
    try:
        guard = engine._summary_spend_guard
        assert guard.max_calls == 24
        assert all(guard.try_record_call(now=float(i)) for i in range(24))
        assert not guard.allows(now=24.0)
    finally:
        engine.shutdown()


def test_concurrent_burst_failures_do_not_open_breaker(monkeypatch):
    # Six summaries start together and the provider blips for all of them.
    workers = 6
    barrier = threading.Barrier(workers)

    def fake(prompt, max_tokens, model="", timeout=None):
        barrier.wait(timeout=5)
        time.sleep(0.01)
        raise RuntimeError("upstream connection reset")

    monkeypatch.setattr(escalation, "_call_llm_for_summary", fake)
    breaker = SummaryCircuitBreaker(failure_threshold=2, cooldown_seconds=300)
    # Only L1 runs concurrently here; stop after it so L2 does not add a
    # second, genuinely sequential failure from the same worker.
    monkeypatch.setattr(escalation, "_build_l2_prompt", lambda *a, **k: "l2")

    l1_failures = []
    original_chain = escalation._invoke_summary_llm_chain

    def l1_only(prompt, *args, **kwargs):
        if prompt == "l2":
            l1_failures.append(1)
            return None
        return original_chain(prompt, *args, **kwargs)

    monkeypatch.setattr(escalation, "_invoke_summary_llm_chain", l1_only)
    threads = [
        threading.Thread(
            target=summarize_with_escalation,
            args=("word " * 500, 500, 200),
            kwargs={"model": "m", "circuit_breaker": breaker},
        )
        for _ in range(workers)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert len(l1_failures) == workers
    assert breaker.allows("m"), "one provider blip across a burst counts once"
    assert breaker._failures["m"] == 1


def test_clones_share_summary_guards(tmp_path):
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "c.db")))
    clone = engine.clone_for_agent()
    try:
        assert clone._summary_spend_guard is engine._summary_spend_guard
        assert clone._summary_circuit_breaker is engine._summary_circuit_breaker
        engine._summary_circuit_breaker.record_failure("m")
        engine._summary_circuit_breaker.record_failure("m")
        assert not clone._summary_circuit_breaker.allows("m")
    finally:
        clone.shutdown()
        engine.shutdown()
