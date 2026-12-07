"""Regressions for the Neon/Sol review of the threshold full sweep (37be3d6)."""

from __future__ import annotations

import threading
import time

import pytest

import hermes_lcm.compaction as compaction_module
from hermes_lcm.tokens import count_message_tokens, count_messages_tokens

from .test_threshold_sweep_budget import (
    _engine,
    _first_word_summary,
    _sweep_messages,
)


class _HostAbort(BaseException):
    """Stands in for /stop, a commit-fence refusal or a host cancellation."""


def _leaf_nodes(instance):
    return sorted(
        (n for n in instance._dag.get_session_nodes("test-session") if n.depth == 0),
        key=lambda n: n.node_id,
    )


# -- 1. mid-sweep abort must not corrupt the DAG on retry ------------------------------


def test_retry_after_mid_sweep_abort_does_not_duplicate_or_write_empty_leaves(tmp_path):
    instance = _engine(
        tmp_path, "abort_retry", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=40,
    )
    calls = {"n": 0}

    def run_request(request, deadline=None, stop_check=None):
        calls["n"] += 1
        if calls["n"] == 3:
            raise _HostAbort()
        return _first_word_summary(request)

    instance._run_leaf_summary_request = run_request
    messages = _sweep_messages(8)
    try:
        with pytest.raises(_HostAbort):
            instance.compress(messages, current_tokens=10_000)
        committed = _leaf_nodes(instance)
        assert [n.summary for n in committed] == ["summary of fact-0", "summary of fact-1"]
        frontier_after_abort = instance._last_compacted_store_id
        assert frontier_after_abort > 0

        # The host kept its raw messages (the commit fence refused the rewrite)
        # and retries the same list.
        instance.compress(messages, current_tokens=10_000)
        nodes = _leaf_nodes(instance)
        assert all(n.source_ids for n in nodes), [n.source_ids for n in nodes]
        covered = [sid for n in nodes for sid in n.source_ids]
        assert len(covered) == len(set(covered)), "a raw row is covered by two leaves"
        summaries = [n.summary for n in nodes]
        assert summaries.count("summary of fact-0") == 1
        assert summaries.count("summary of fact-1") == 1
        assert instance._last_compacted_store_id >= frontier_after_abort
    finally:
        instance.shutdown()


def test_leaf_frontier_never_moves_backwards(tmp_path, monkeypatch):
    instance = _engine(
        tmp_path, "frontier_monotonic", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=40,
    )
    instance._run_leaf_summary_request = (
        lambda request, deadline=None, stop_check=None: _first_word_summary(request)
    )
    try:
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        frontier = instance._last_compacted_store_id
        assert frontier > 0
        seen = []
        real_persist = instance._persist_frontier_marker

        def recording_persist():
            seen.append(instance._last_compacted_store_id)
            real_persist()

        monkeypatch.setattr(instance, "_persist_frontier_marker", recording_persist)
        # Replaying the same already-compacted list must never rewind the frontier.
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        assert all(value >= frontier for value in seen)
        assert instance._last_compacted_store_id >= frontier
    finally:
        instance.shutdown()


def test_retry_recognises_leaf_whose_frontier_write_was_lost(tmp_path):
    """Sol: the node insert commits before the frontier write; a crash between them."""
    instance = _engine(
        tmp_path, "lost_frontier", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=40,
    )
    calls = {"n": 0}

    def run_request(request, deadline=None, stop_check=None):
        calls["n"] += 1
        if calls["n"] == 3:
            raise _HostAbort()
        return _first_word_summary(request)

    instance._run_leaf_summary_request = run_request
    messages = _sweep_messages(8)
    try:
        with pytest.raises(_HostAbort):
            instance.compress(messages, current_tokens=10_000)
        # Simulate losing the frontier write of the second committed leaf.
        first_leaf = _leaf_nodes(instance)[0]
        instance._last_compacted_store_id = max(first_leaf.source_ids)
        instance.compress(messages, current_tokens=10_000)
        nodes = _leaf_nodes(instance)
        covered = [sid for n in nodes for sid in n.source_ids]
        assert all(n.source_ids for n in nodes)
        assert len(covered) == len(set(covered))
        assert [n.summary for n in nodes].count("summary of fact-1") == 1
    finally:
        instance.shutdown()


# -- 2. parallel prefetch must leave room to rescue the oldest chunk ------------------


def test_parallel_chunk0_retry_with_full_lookahead_still_persists_progress(tmp_path):
    """Neon critical #2: p=6, M=12, chunk 0 fails retryably -> 0 progress before."""
    gate = threading.Event()
    lock = threading.Lock()
    active = {"now": 0, "peak": 0}

    def run_request(request, deadline=None, stop_check=None):
        with lock:
            active["now"] += 1
            active["peak"] = max(active["peak"], active["now"])
        try:
            first = request["text"].split()[1]
            if first == "fact-0" and request["message_count"] > 1:
                # Let the look-ahead fill before the oldest chunk fails.
                gate.wait(0.3)
                raise TimeoutError("provider read timed out")
            time.sleep(0.01)
            return _first_word_summary(request)
        finally:
            with lock:
                active["now"] -= 1

    instance = _engine(
        tmp_path, "chunk0_rescue", threshold_full_sweep_parallelism=6,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=12,
    )
    instance._config.leaf_chunk_tokens = count_message_tokens(_sweep_messages(1)[1]) * 2
    instance._run_leaf_summary_request = run_request
    try:
        instance.compress(_sweep_messages(40), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        nodes = _leaf_nodes(instance)
        assert telemetry["leaf_passes"] >= 1, telemetry
        assert nodes and nodes[0].summary == "summary of fact-0"
        # Started calls never exceed the pass budget.
        assert telemetry["leaf_passes"] + telemetry["prefetch_wasted"] <= 12
        # Inline rescue plus running workers never exceed the parallelism.
        assert active["peak"] <= 6
    finally:
        instance.shutdown()


def test_prefetcher_reclaims_tail_most_queued_chunk():
    started = []
    release = threading.Event()

    def summarize(request, stop_check):
        started.append(request)
        release.wait(2)
        return ("s", 1)

    prefetcher = compaction_module.LeafSummaryPrefetcher(workers=1, summarize=summarize)
    messages = [{"role": "user", "content": f"m{i}"} for i in range(4)]
    try:
        prefetcher.plan(
            messages, select=lambda rest, position: rest[:1],
            prepare=lambda chunk: ((id(chunk[0]),), chunk[0]["content"]),
            max_chunks=4, can_submit=lambda: True,
        )
        time.sleep(0.05)
        assert prefetcher.pending() == 4
        # One worker is busy with m0; m3 is the tail-most queued chunk.
        assert prefetcher.reclaim_queued(1) == 1
        assert prefetcher.pending() == 3
        assert id(messages[3]) not in prefetcher._plan
        assert prefetcher.wasted == 0
    finally:
        release.set()
        prefetcher.close()


def test_inline_rescue_shares_the_parallelism_limit_with_workers(tmp_path):
    """Sol: at parallelism 2 the inline rescue made a third concurrent call."""
    lock = threading.Lock()
    active = {"now": 0, "peak": 0}

    def run_request(request, deadline=None, stop_check=None):
        with lock:
            active["now"] += 1
            active["peak"] = max(active["peak"], active["now"])
        try:
            first = request["text"].split()[1]
            if first == "fact-0" and request["message_count"] > 1:
                time.sleep(0.05)
                raise TimeoutError("provider read timed out")
            # Younger chunks stay busy long enough to overlap the rescue.
            time.sleep(0.2)
            return _first_word_summary(request)
        finally:
            with lock:
                active["now"] -= 1

    instance = _engine(
        tmp_path, "rescue_concurrency", threshold_full_sweep_parallelism=2,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=40,
    )
    instance._config.leaf_chunk_tokens = count_message_tokens(_sweep_messages(1)[1]) * 2
    instance._run_leaf_summary_request = run_request
    try:
        instance.compress(_sweep_messages(10), current_tokens=10_000)
        nodes = _leaf_nodes(instance)
        assert nodes[0].summary == "summary of fact-0"
        assert active["peak"] <= 2, active
    finally:
        instance.shutdown()


# -- 6. the sweep budget starts at compress() entry ---------------------------------


def test_slow_ingest_is_charged_to_the_sweep_budget(tmp_path, monkeypatch):
    clock = {"now": 1_000.0}
    monkeypatch.setattr(compaction_module.time, "monotonic", lambda: clock["now"])
    instance = _engine(
        tmp_path, "slow_ingest", threshold_full_sweep_max_seconds=100.0,
        threshold_full_sweep_min_call_seconds=30.0, threshold_full_sweep_max_passes=40,
    )
    real_ingest = instance._ingest_messages

    def slow_ingest(messages):
        clock["now"] += 80.0  # leaves 20s of a 100s budget: below the 30s floor
        return real_ingest(messages)

    calls = []
    monkeypatch.setattr(instance, "_ingest_messages", slow_ingest)
    monkeypatch.setattr(
        instance, "_run_leaf_summary_request",
        lambda request, deadline=None, stop_check=None: calls.append(deadline)
        or _first_word_summary(request),
    )
    try:
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert calls == []
        assert telemetry["stop_reason"] == "time_budget_exhausted"
    finally:
        instance.shutdown()


# -- 7. any Codex summary route (primary or fallback) forces a sequential sweep -------


def test_codex_fallback_summary_route_forces_sequential_sweep(tmp_path, monkeypatch):
    seen_models = []

    def detector(model):
        seen_models.append(model)
        return model == "openai-codex/gpt-5.5"

    monkeypatch.setattr(compaction_module, "hermes_compression_route_is_openai_codex", detector)
    instance = _engine(
        tmp_path, "codex_fallback", threshold_full_sweep_parallelism=4,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=40,
        summary_model="cli-proxy/claude-sonnet",
        summary_fallback_models=["openai-codex/gpt-5.5"],
    )
    names = []

    def run_request(request, deadline=None, stop_check=None):
        names.append(threading.current_thread().name)
        return _first_word_summary(request)

    instance._run_leaf_summary_request = run_request
    try:
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert "openai-codex/gpt-5.5" in seen_models
        assert telemetry["parallelism"] == 1
        assert not any(name.startswith("lcm-sweep-leaf") for name in names)
    finally:
        instance.shutdown()


# -- 3. target-token sweep still condenses and repairs ------------------------------


def test_active_target_sweep_condenses_oversized_summary_frontier(tmp_path, monkeypatch):
    messages = _sweep_messages(12, words=200)
    total = count_messages_tokens(messages)
    instance = _engine(
        tmp_path, "target_condense", threshold_full_sweep_target_tokens=total // 2,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=40,
        summary_prefix_target_tokens=1,
    )
    monkeypatch.setattr(
        instance, "_run_leaf_summary_request",
        lambda request, deadline=None, stop_check=None: ("leaf summary " * 20, 1),
    )
    condensed = []

    def fake_condensation(*, target_tokens, pass_budget, deadline, focus_topic=None):
        condensed.append((target_tokens, pass_budget, deadline))
        return 1, "summary_prefix_target_reached"

    monkeypatch.setattr(instance, "_run_threshold_sweep_condensation", fake_condensation)
    try:
        instance.compress(messages, current_tokens=total)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["stop_reason"] == "active_target_reached"
        assert condensed, "condensation never ran after the active target was reached"
        assert condensed[0][1] == 40 - telemetry["leaf_passes"]
        assert telemetry["condensation_passes"] == 1
    finally:
        instance.shutdown()


def test_threshold_sweep_runs_one_deadline_safe_degraded_repair(tmp_path, monkeypatch):
    instance = _engine(
        tmp_path, "sweep_repair", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=40,
    )
    repairs = []

    def fake_repair(deadline=None):
        repairs.append(deadline)
        instance._degraded_repair_call_started = True
        return True

    monkeypatch.setattr(instance, "_maybe_repair_degraded_summary", fake_repair)
    monkeypatch.setattr(
        instance, "_run_leaf_summary_request",
        lambda request, deadline=None, stop_check=None: _first_word_summary(request),
    )
    budgets = []
    monkeypatch.setattr(
        instance, "_run_threshold_sweep_condensation",
        lambda *, target_tokens, pass_budget, deadline, focus_topic=None: (
            budgets.append(pass_budget) or (0, "summary_prefix_target_reached")
        ),
    )
    try:
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert len(repairs) == 1
        assert isinstance(repairs[0], float)  # bound to the sweep deadline
        # The repair call is charged to the shared pass budget.
        assert budgets == [40 - telemetry["leaf_passes"] - 1]
    finally:
        instance.shutdown()


def test_degraded_repair_refuses_when_no_call_fits_the_deadline(tmp_path, monkeypatch):
    import hermes_lcm.engine as engine_module

    instance = _engine(tmp_path, "repair_deadline", threshold_full_sweep_min_call_seconds=30.0)
    instance._config.degraded_summary_repair_enabled = True
    calls = []
    monkeypatch.setattr(
        engine_module, "summarize_with_escalation", lambda **kw: calls.append(kw) or ("x", 1)
    )
    monkeypatch.setattr(instance._dag, "next_degraded_node", lambda session_id: object())
    try:
        assert instance._maybe_repair_degraded_summary(deadline=time.monotonic() + 5.0) is False
        assert calls == []
    finally:
        instance.shutdown()


def test_no_leaf_sweep_condenses_oversized_summary_prefix(tmp_path, monkeypatch):
    """Sol: nothing raw left, summary prefix over target -> the sweep used to no-op."""
    instance = _engine(
        tmp_path, "no_leaf_condense", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=40,
    )
    monkeypatch.setattr(
        instance, "_run_leaf_summary_request",
        lambda request, deadline=None, stop_check=None: _first_word_summary(request),
    )
    messages = _sweep_messages(6)
    try:
        compacted = instance.compress(messages, current_tokens=10_000)
        frontier_tokens = instance._summary_frontier_tokens()
        assert frontier_tokens > 0
        instance._config.summary_prefix_target_tokens = 1
        condensed = []
        monkeypatch.setattr(
            instance, "_run_threshold_sweep_condensation",
            lambda *, target_tokens, pass_budget, deadline, focus_topic=None: (
                condensed.append(target_tokens) or (1, "summary_prefix_target_reached")
            ),
        )
        instance.compress(compacted, current_tokens=10_000)
        assert condensed == [1]
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["condensation_passes"] == 1
        assert instance.get_status()["last_compression_status"] == "compacted"
    finally:
        instance.shutdown()


# -- 5. host idle / cache-expiry compaction below threshold ---------------------------


def _idle_engine(tmp_path, name, **overrides):
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.engine import LCMEngine

    settings = {
        "fresh_tail_count": 2,
        "leaf_chunk_tokens": 1,
        "database_path": str(tmp_path / f"{name}.db"),
    }
    settings.update(overrides)
    instance = LCMEngine(config=LCMConfig(**settings))
    instance.on_session_start("idle-session", platform="cli", context_length=200_000)
    instance.threshold_tokens = 100_000
    return instance


def _idle_messages(count):
    return [{"role": "system", "content": "system"}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"idle-{i} " + "word " * 30}
        for i in range(count)
    ] + [
        {"role": "user", "content": "fresh request"},
        {"role": "assistant", "content": "fresh answer"},
    ]


def test_compress_signature_accepts_optional_trigger():
    import inspect

    from hermes_lcm.engine import LCMEngine

    params = inspect.signature(LCMEngine.compress).parameters
    assert "trigger" in params and params["trigger"].default is None
    for name in ("current_tokens", "focus_topic", "force"):
        assert name in params


def test_idle_trigger_compacts_below_threshold_with_bounded_passes(tmp_path, monkeypatch):
    import hermes_lcm.engine as engine_module

    instance = _idle_engine(tmp_path, "idle_trigger")
    calls = []
    monkeypatch.setattr(
        engine_module, "summarize_with_escalation",
        lambda **kw: calls.append(kw) or ("idle summary", 1),
    )
    messages = _idle_messages(12)
    try:
        # Below threshold without a trigger: the threshold gate keeps it a no-op.
        out = instance.compress(messages, current_tokens=20_000)
        assert out == messages and calls == []
        assert instance.last_compression_rough_tokens == 0

        out = instance.compress(messages, current_tokens=20_000, trigger="idle")
        assert instance.get_status()["last_compression_status"] == "compacted"
        assert len(out) < len(messages)
        leaf_calls = [c for c in calls if not c.get("source_provenance", {}).get("node_ids")]
        # Bounded by the normal leaf pass limit (dynamic chunking: 4), not a sweep.
        assert 1 <= len(leaf_calls) <= 4
        assert instance.last_compression_rough_tokens == count_messages_tokens(out)
    finally:
        instance.shutdown()


def test_second_idle_fire_with_no_new_messages_is_a_noop(tmp_path, monkeypatch):
    import hermes_lcm.engine as engine_module

    # Fixed small chunks: the bounded idle pass leaves raw backlog behind,
    # exactly the "compacted but still above the floor" session.
    instance = _idle_engine(
        tmp_path, "idle_twice", leaf_chunk_tokens=40, dynamic_leaf_chunk_max=40,
        dynamic_leaf_chunk_enabled=True,
    )
    instance.threshold_tokens = 100_000
    calls = []
    monkeypatch.setattr(
        engine_module, "summarize_with_escalation",
        lambda **kw: calls.append(kw) or ("idle summary", 1),
    )
    try:
        out = instance.compress(_idle_messages(30), current_tokens=20_000, trigger="idle")
        assert instance.get_status()["last_compression_status"] == "compacted"
        first_calls = len(calls)
        baseline = instance.last_compression_rough_tokens
        assert baseline > 0
        # Same context, next idle window: nothing new to summarize.
        again = instance.compress(out, current_tokens=baseline, trigger="cache_expiry")
        assert len(calls) == first_calls
        assert instance.get_status()["last_compression_status"] in {"noop", "sanitized"}
        assert len(again) == len(out)
        assert instance.last_compression_rough_tokens == baseline
    finally:
        instance.shutdown()


def test_idle_trigger_read_from_host_attempt_seed(tmp_path, monkeypatch):
    """Hermes does not pass ``trigger`` as a kwarg; it seeds the engine before dispatch."""
    import hermes_lcm.engine as engine_module

    instance = _idle_engine(tmp_path, "idle_seed")
    calls = []
    monkeypatch.setattr(
        engine_module, "summarize_with_escalation",
        lambda **kw: calls.append(kw) or ("idle summary", 1),
    )
    messages = _idle_messages(12)
    try:
        instance._compression_telemetry_seed = {"attempt_id": "a1", "trigger_source": "idle"}
        instance.compress(messages, current_tokens=20_000)
        assert calls, "a seeded idle attempt must compact below threshold"
        # The same (stale) seed object must not widen a later compaction.
        calls.clear()
        fresh = _idle_engine(tmp_path, "idle_seed_stale")
        try:
            seed = {"attempt_id": "a2", "trigger_source": "idle"}
            fresh._compression_telemetry_seed = seed
            fresh._consumed_compression_seed = seed
            monkeypatch.setattr(
                engine_module, "summarize_with_escalation",
                lambda **kw: calls.append(kw) or ("x", 1),
            )
            fresh.compress(_idle_messages(12), current_tokens=20_000)
            assert calls == []
        finally:
            fresh.shutdown()
    finally:
        instance.shutdown()


def test_last_compression_rough_tokens_survives_engine_rebuild(tmp_path, monkeypatch):
    import hermes_lcm.engine as engine_module

    monkeypatch.setattr(engine_module, "summarize_with_escalation", lambda **kw: ("s", 1))
    first = _idle_engine(tmp_path, "idle_rebuild")
    try:
        first.compress(_idle_messages(12), current_tokens=20_000, trigger="idle")
        baseline = first.last_compression_rough_tokens
        assert baseline > 0
    finally:
        first.shutdown()
    rebuilt = _idle_engine(tmp_path, "idle_rebuild")
    try:
        assert rebuilt.last_compression_rough_tokens == baseline
    finally:
        rebuilt.shutdown()


# -- 4. back-to-back preflight sweeps share one wall-time budget ----------------------


def test_three_back_to_back_sweeps_do_not_spend_three_budgets(tmp_path, monkeypatch):
    """Hermes' _run_preflight_passes calls compress() up to 3x while still over threshold."""
    clock = {"now": 5_000.0}
    monkeypatch.setattr(compaction_module.time, "monotonic", lambda: clock["now"])
    instance = _engine(
        tmp_path, "preflight_stack", threshold_full_sweep_max_seconds=120.0,
        threshold_full_sweep_min_call_seconds=30.0, threshold_full_sweep_max_passes=40,
    )
    calls = []

    def slow_summary(request, deadline=None, stop_check=None):
        calls.append(clock["now"])
        clock["now"] += 50.0
        return _first_word_summary(request)

    monkeypatch.setattr(instance, "_run_leaf_summary_request", slow_summary)
    started = clock["now"]
    stops = []
    try:
        messages = _sweep_messages(40)
        for _ in range(3):
            messages = instance.compress(messages, current_tokens=500_000)
            stops.append(instance.get_status()["threshold_full_sweep"]["stop_reason"])
        assert clock["now"] - started <= 120.0 + 50.0  # one budget (+ one in-flight call)
        assert len(calls) <= 3
        assert stops[0] == "time_budget_exhausted"
        assert stops[1:] == ["sweep_window_exhausted", "sweep_window_exhausted"]
        # Once the window has passed, the next turn gets a fresh budget.
        clock["now"] += 500.0
        before = len(calls)
        instance.compress(messages, current_tokens=500_000)
        assert len(calls) > before
    finally:
        instance.shutdown()


def test_sweep_after_pass_budget_stop_is_skipped_within_window(tmp_path, monkeypatch):
    clock = {"now": 9_000.0}
    monkeypatch.setattr(compaction_module.time, "monotonic", lambda: clock["now"])
    instance = _engine(
        tmp_path, "preflight_share", threshold_full_sweep_max_seconds=100.0,
        threshold_full_sweep_min_call_seconds=30.0, threshold_full_sweep_max_passes=2,
    )
    deadlines = []

    def summary(request, deadline=None, stop_check=None):
        deadlines.append(deadline)
        clock["now"] += 10.0
        return _first_word_summary(request)

    monkeypatch.setattr(instance, "_run_leaf_summary_request", summary)
    try:
        messages = instance.compress(_sweep_messages(20), current_tokens=500_000)
        # A pass-budget stop also blocks a same-window retry.
        assert instance.get_status()["threshold_full_sweep"]["stop_reason"] == "pass_budget_exhausted"
        count = len(deadlines)
        instance.compress(messages, current_tokens=500_000)
        assert len(deadlines) == count
        assert instance.get_status()["last_compression_noop_reason"].startswith(
            "threshold full sweep skipped"
        )
    finally:
        instance.shutdown()


def test_sweep_after_completed_sweep_gets_only_the_remaining_window(tmp_path, monkeypatch):
    clock = {"now": 7_000.0}
    monkeypatch.setattr(compaction_module.time, "monotonic", lambda: clock["now"])
    instance = _engine(
        tmp_path, "preflight_remaining", threshold_full_sweep_max_seconds=100.0,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=40,
    )
    deadlines = []

    def summary(request, deadline=None, stop_check=None):
        deadlines.append(deadline)
        clock["now"] += 5.0
        return _first_word_summary(request)

    monkeypatch.setattr(instance, "_run_leaf_summary_request", summary)
    try:
        out = instance.compress(_sweep_messages(4), current_tokens=500_000)
        assert instance.get_status()["threshold_full_sweep"]["stop_reason"] != "time_budget_exhausted"
        first_deadline = deadlines[0]
        assert first_deadline == 7_100.0
        deadlines.clear()
        more = out[:-2] + _sweep_messages(4, prefix="later")[1:]
        instance.compress(more, current_tokens=500_000)
        assert deadlines and all(d == first_deadline for d in deadlines)
    finally:
        instance.shutdown()
