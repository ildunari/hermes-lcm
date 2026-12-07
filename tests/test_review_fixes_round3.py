"""Regressions for Neon's round-2 review of PR #14 (1ad1b4b)."""

from __future__ import annotations

from concurrent.futures import CancelledError

import pytest

import hermes_lcm.compaction as compaction_module

from .test_review_fixes_sweep import _leaf_nodes
from .test_threshold_sweep_budget import _engine, _first_word_summary, _sweep_messages


# -- Neon R2 #1: a skipped sweep must not re-arm (slide) the cooldown ----------------


def test_skipped_turns_do_not_slide_the_sweep_cooldown(tmp_path, monkeypatch):
    clock = {"now": 3_000.0}
    monkeypatch.setattr(compaction_module.time, "monotonic", lambda: clock["now"])
    instance = _engine(
        tmp_path, "no_slide", threshold_full_sweep_max_seconds=120.0,
        threshold_full_sweep_min_call_seconds=30.0, threshold_full_sweep_max_passes=40,
    )
    calls = []

    def slow_summary(request, deadline=None, stop_check=None):
        calls.append(clock["now"])
        clock["now"] += 45.0
        return _first_word_summary(request)

    monkeypatch.setattr(instance, "_run_leaf_summary_request", slow_summary)
    try:
        messages = _sweep_messages(80)
        messages = instance.compress(messages, current_tokens=500_000)
        first = instance.get_status()["threshold_full_sweep"]["stop_reason"]
        assert first == "time_budget_exhausted"
        stop_at = clock["now"]
        # Turns every 20s: inside the 30s cooldown the first is skipped, but
        # the skip must not push the cooldown forward.
        clock["now"] = stop_at + 20.0
        before = len(calls)
        messages = instance.compress(messages, current_tokens=500_000)
        assert instance.get_status()["threshold_full_sweep"]["stop_reason"] == "sweep_window_exhausted"
        assert len(calls) == before
        clock["now"] = stop_at + 40.0
        instance.compress(messages, current_tokens=500_000)
        assert len(calls) > before, "cooldown slid forward on a skipped turn"
    finally:
        instance.shutdown()


# -- Neon R2 #2: cancellation propagates out of every sweep stage --------------------


def test_cancellation_after_a_persisted_pass_aborts_the_sweep(tmp_path):
    instance = _engine(
        tmp_path, "cancel_pass2", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=12,
    )
    calls = []

    def run_request(request, deadline=None, stop_check=None):
        calls.append(1)
        if len(calls) == 2:
            raise CancelledError()
        return _first_word_summary(request)

    instance._run_leaf_summary_request = run_request
    try:
        with pytest.raises(CancelledError):
            instance.compress(_sweep_messages(40), current_tokens=500_000)
        assert len(_leaf_nodes(instance)) == 1
    finally:
        instance.shutdown()


def test_worker_cancellation_is_not_retried_inline(tmp_path):
    instance = _engine(
        tmp_path, "cancel_worker", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=12, threshold_full_sweep_parallelism=2,
    )
    chunk0_calls = []

    def run_request(request, deadline=None, stop_check=None):
        # Cancel the oldest chunk by identity, never by call order: the two
        # workers race, so whichever runs first must not decide the outcome.
        if "fact-0 " in request["text"]:
            chunk0_calls.append(request["message_count"])
            raise CancelledError()
        return _first_word_summary(request)

    instance._run_leaf_summary_request = run_request
    try:
        with pytest.raises(CancelledError):
            instance.compress(_sweep_messages(40), current_tokens=500_000)
        # The cancelled oldest chunk is never retried inline, and nothing
        # persists ahead of it (leaves are published oldest-first).
        assert len(chunk0_calls) == 1
        assert _leaf_nodes(instance) == []
    finally:
        instance.shutdown()


def test_cancellation_during_sweep_condensation_propagates(tmp_path, monkeypatch):
    instance = _engine(tmp_path, "cancel_condense", threshold_full_sweep_min_call_seconds=0)

    def boom(*args, **kwargs):
        raise CancelledError()

    monkeypatch.setattr(instance, "_summary_frontier_tokens", lambda: 10**9)
    monkeypatch.setattr(instance, "_select_threshold_sweep_condensation_group", lambda: [object(), object()])
    monkeypatch.setattr(instance, "_condense_summary_nodes", boom)
    try:
        with pytest.raises(CancelledError):
            instance._run_threshold_sweep_condensation(
                target_tokens=1, pass_budget=3, deadline=compaction_module.time.monotonic() + 60,
                focus_topic=None,
            )
    finally:
        instance.shutdown()
