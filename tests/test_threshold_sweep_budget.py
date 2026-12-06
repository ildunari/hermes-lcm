"""Threshold full sweep: configurable budget, deadline-safe calls, parallel leaves."""

from __future__ import annotations

import os
import threading
import time

import pytest

import hermes_lcm.engine as engine_module
import hermes_lcm.escalation as escalation_module
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.escalation import SummaryDeadlineExhausted, summarize_with_escalation
from hermes_lcm.tokens import count_messages_tokens


def _sweep_messages(count: int, *, words: int = 20, prefix: str = "fact") -> list[dict]:
    messages = [{"role": "system", "content": "system"}]
    for index in range(count):
        messages.append({
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"{prefix}-{index} " + ("token " * words),
        })
    messages += [
        {"role": "user", "content": "fresh request"},
        {"role": "assistant", "content": "fresh answer"},
    ]
    return messages


def _engine(tmp_path, name: str, **overrides) -> LCMEngine:
    settings = {
        "fresh_tail_count": 2,
        "leaf_chunk_tokens": 1,
        "threshold_full_sweep_enabled": True,
        "summary_prefix_target_tokens": 1_000_000,
        "database_path": str(tmp_path / f"{name}.db"),
    }
    settings.update(overrides)
    instance = LCMEngine(config=LCMConfig(**settings))
    instance._session_id = "test-session"
    instance.threshold_tokens = 1
    return instance


def _first_word_summary(request) -> tuple[str, int]:
    labels = [line.split()[1] for line in request["text"].splitlines() if line.startswith("[")]
    return "summary of " + " ".join(labels), 1


# -- settings -----------------------------------------------------------------


def test_sweep_budget_defaults_match_previous_constants():
    config = LCMConfig()
    assert config.threshold_full_sweep_max_passes == 12
    assert config.threshold_full_sweep_max_seconds == 120.0
    assert config.threshold_full_sweep_parallelism == 1
    assert config.threshold_full_sweep_target_tokens == 0
    assert config.threshold_full_sweep_min_call_seconds == 30.0


def test_sweep_budget_reads_plugin_settings_and_env(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    for key in (
        "LCM_THRESHOLD_FULL_SWEEP_MAX_PASSES",
        "LCM_THRESHOLD_FULL_SWEEP_MAX_SECONDS",
        "LCM_THRESHOLD_FULL_SWEEP_MIN_CALL_SECONDS",
        "LCM_THRESHOLD_FULL_SWEEP_PARALLELISM",
        "LCM_THRESHOLD_FULL_SWEEP_TARGET_TOKENS",
    ):
        monkeypatch.delenv(key, raising=False)
    settings = {
        "threshold_full_sweep_max_passes": 30,
        "threshold_full_sweep_max_seconds": "150",
        "threshold_full_sweep_min_call_seconds": 45,
        "threshold_full_sweep_parallelism": 6,
        "threshold_full_sweep_target_tokens": 110_000,
    }

    class _Ctx:
        def get_config(self, key, default=None):
            return settings.get(key, default)

    config = LCMConfig.from_plugin_context(_Ctx())
    assert config.threshold_full_sweep_max_passes == 30
    assert config.threshold_full_sweep_max_seconds == 150.0
    assert config.threshold_full_sweep_min_call_seconds == 45.0
    assert config.threshold_full_sweep_parallelism == 6
    assert config.threshold_full_sweep_target_tokens == 110_000

    monkeypatch.setenv("LCM_THRESHOLD_FULL_SWEEP_MAX_PASSES", "7")
    assert LCMConfig.from_plugin_context(_Ctx()).threshold_full_sweep_max_passes == 7
    assert os.environ["LCM_THRESHOLD_FULL_SWEEP_MAX_PASSES"] == "7"


def test_configured_pass_budget_replaces_constant(tmp_path, monkeypatch):
    instance = _engine(
        tmp_path, "pass_budget", threshold_full_sweep_max_passes=3,
        threshold_full_sweep_min_call_seconds=0,
    )
    monkeypatch.setattr(
        instance,
        "_summarize_leaf_chunk_with_rescue",
        lambda chunk, focus_topic=None, deadline=None: (
            chunk, count_messages_tokens(chunk), "bounded", 1, 0
        ),
    )
    try:
        instance.compress(_sweep_messages(10), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["leaf_passes"] == 3
        assert telemetry["stop_reason"] == "pass_budget_exhausted"
        assert telemetry["max_passes"] == 3
    finally:
        instance.shutdown()


def test_lcm_status_reports_configured_sweep_budget(tmp_path):
    import json

    from hermes_lcm import tools as lcm_tools

    instance = _engine(
        tmp_path, "status", threshold_full_sweep_max_passes=30,
        threshold_full_sweep_max_seconds=150.0, threshold_full_sweep_parallelism=6,
    )
    try:
        payload = json.loads(lcm_tools.lcm_status({}, engine=instance))
        assert payload["config"]["threshold_full_sweep_max_passes"] == 30
        assert payload["config"]["threshold_full_sweep_max_seconds"] == 150.0
        assert payload["config"]["threshold_full_sweep_parallelism"] == 6
    finally:
        instance.shutdown()


# -- deadline-safe calls ----------------------------------------------------------


def test_escalation_refuses_call_below_min_seconds_without_spend_or_fallback(monkeypatch):
    calls = []
    monkeypatch.setattr(
        escalation_module, "_call_llm_for_summary",
        lambda *args, **kwargs: calls.append(kwargs) or "never",
    )
    deadline = time.monotonic() + 5.0
    with pytest.raises(SummaryDeadlineExhausted):
        summarize_with_escalation(
            text="source " * 200, source_tokens=400, token_budget=100,
            deadline=deadline, min_call_seconds=30.0,
        )
    assert calls == []


def test_escalation_does_not_start_l2_once_budget_is_too_short(monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(escalation_module.time, "monotonic", lambda: clock["now"])
    timeouts = []

    def failing_l1(prompt, max_tokens, model="", timeout=None):
        timeouts.append(timeout)
        clock["now"] = 95.0  # L1 used most of the budget and failed
        return None

    monkeypatch.setattr(escalation_module, "_call_llm_for_summary", failing_l1)
    with pytest.raises(SummaryDeadlineExhausted):
        summarize_with_escalation(
            text="source " * 200, source_tokens=400, token_budget=100,
            timeout=60.0, deadline=100.0, min_call_seconds=30.0,
        )
    assert timeouts == [60.0]


def test_escalation_without_deadline_keeps_l3_fallback(monkeypatch):
    monkeypatch.setattr(escalation_module, "_call_llm_for_summary", lambda *a, **k: None)
    summary, level = summarize_with_escalation(
        text="source " * 2000, source_tokens=4000, token_budget=100,
    )
    assert level == 3 and summary


def test_sweep_stops_before_a_call_that_cannot_finish(tmp_path, monkeypatch):
    """The live failure: 4 passes used 118s of 120s and a 2s call was sent."""
    instance = _engine(
        tmp_path, "min_call", threshold_full_sweep_max_seconds=120.0,
        threshold_full_sweep_min_call_seconds=30.0,
    )
    clock = {"now": 0.0}
    monkeypatch.setattr(engine_module.time, "monotonic", lambda: clock["now"])
    import hermes_lcm.compaction as compaction_module
    monkeypatch.setattr(compaction_module.time, "monotonic", lambda: clock["now"])
    provider_timeouts = []

    def fake_summary(**kwargs):
        provider_timeouts.append(kwargs["timeout"])
        clock["now"] += 29.5
        return "real summary", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", fake_summary)
    try:
        instance.compress(_sweep_messages(12), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["leaf_passes"] == 4
        assert telemetry["stop_reason"] == "time_budget_exhausted"
        assert telemetry["status"] == "partial"
        assert all(timeout >= 30.0 for timeout in provider_timeouts)
        assert instance._dag.count_degraded_nodes("test-session") == 0
    finally:
        instance.shutdown()


def test_condensation_respects_min_call_seconds(tmp_path, monkeypatch):
    instance = _engine(tmp_path, "condense_min_call", threshold_full_sweep_min_call_seconds=30.0)
    monkeypatch.setattr(engine_module.time, "monotonic", lambda: 80.0)
    calls = []
    monkeypatch.setattr(
        engine_module, "summarize_with_escalation",
        lambda **kwargs: calls.append(kwargs) or ("x", 1),
    )
    monkeypatch.setattr(instance, "_summary_frontier_tokens", lambda: 10_000)
    try:
        passes, reason = instance._run_threshold_sweep_condensation(
            target_tokens=100, pass_budget=5, deadline=100.0,
        )
        assert (passes, reason) == (0, "time_budget_exhausted")
        assert calls == []
    finally:
        instance.shutdown()


# -- parallel leaf summaries ------------------------------------------------------


def _run_sweep(tmp_path, monkeypatch, name, *, parallelism, delay=0.0, count=12, **overrides):
    instance = _engine(
        tmp_path, name, threshold_full_sweep_parallelism=parallelism,
        threshold_full_sweep_min_call_seconds=0, **overrides,
    )
    active = {"now": 0, "peak": 0}
    lock = threading.Lock()
    threads = set()

    def run_request(request, deadline=None):
        with lock:
            active["now"] += 1
            active["peak"] = max(active["peak"], active["now"])
            threads.add(threading.current_thread().name)
        try:
            if delay:
                time.sleep(delay)
            return _first_word_summary(request)
        finally:
            with lock:
                active["now"] -= 1

    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    messages = _sweep_messages(count)
    started = time.monotonic()
    compressed = instance.compress(messages, current_tokens=count_messages_tokens(messages))
    elapsed = time.monotonic() - started
    nodes = sorted(instance._dag.get_session_nodes("test-session"), key=lambda n: n.node_id)
    telemetry = instance.get_status()["threshold_full_sweep"]
    return instance, compressed, nodes, telemetry, active["peak"], elapsed, threads


def test_parallel_sweep_matches_sequential_nodes(tmp_path, monkeypatch):
    seq, seq_out, seq_nodes, seq_tel, _, _, _ = _run_sweep(
        tmp_path, monkeypatch, "seq", parallelism=1, threshold_full_sweep_max_passes=40,
    )
    par, par_out, par_nodes, par_tel, peak, _, threads = _run_sweep(
        tmp_path, monkeypatch, "par", parallelism=4, threshold_full_sweep_max_passes=40,
    )
    try:
        assert [n.summary for n in par_nodes] == [n.summary for n in seq_nodes]
        assert [n.source_ids for n in par_nodes] == [n.source_ids for n in seq_nodes]
        assert [m.get("content") for m in par_out] == [m.get("content") for m in seq_out]
        assert par_tel["leaf_passes"] == seq_tel["leaf_passes"] == 12
        assert par_tel["stop_reason"] == seq_tel["stop_reason"]
        assert par_tel["parallelism"] == 4
        assert par_tel["prefetch_submitted"] >= 1
        assert any(name.startswith("lcm-sweep-leaf") for name in threads)
        # Nodes persist strictly oldest first.
        firsts = [min(n.source_ids) for n in par_nodes if n.depth == 0]
        assert firsts == sorted(firsts)
    finally:
        seq.shutdown()
        par.shutdown()


def test_parallel_sweep_overlaps_calls_and_is_faster(tmp_path, monkeypatch):
    seq, *_rest, seq_elapsed, _ = _run_sweep(
        tmp_path, monkeypatch, "seq_t", parallelism=1, delay=0.05,
        threshold_full_sweep_max_passes=40,
    )
    par, _out, _nodes, _tel, peak, par_elapsed, _ = _run_sweep(
        tmp_path, monkeypatch, "par_t", parallelism=4, delay=0.05,
        threshold_full_sweep_max_passes=40,
    )
    try:
        assert peak > 1
        assert peak <= 4
        assert par_elapsed < seq_elapsed * 0.7
    finally:
        seq.shutdown()
        par.shutdown()


def test_freed_worker_starts_next_chunk_while_oldest_is_still_running(tmp_path, monkeypatch):
    """A slow oldest chunk must not idle the other workers until it finishes."""
    instance = _engine(
        tmp_path, "par_queue", threshold_full_sweep_parallelism=2,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=40,
    )
    started = []
    lock = threading.Lock()
    slow_release = threading.Event()

    def run_request(request, deadline=None):
        label = request["text"].split()[1]
        with lock:
            started.append(label)
        if label == "fact-0":
            # Hold the oldest chunk until two later chunks have started.
            slow_release.wait(timeout=5)
        elif len(started) >= 3:
            slow_release.set()
        return _first_word_summary(request)

    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    try:
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        assert slow_release.is_set()
        assert started[0] == "fact-0" and "fact-2" in started[:3]
        nodes = sorted(instance._dag.get_session_nodes("test-session"), key=lambda n: n.node_id)
        assert [n.summary for n in nodes][:3] == [
            "summary of fact-0", "summary of fact-1", "summary of fact-2",
        ]
    finally:
        instance.shutdown()


def test_parallel_sweep_never_starts_more_calls_than_pass_budget(tmp_path, monkeypatch):
    instance, _out, nodes, telemetry, _peak, _elapsed, _ = _run_sweep(
        tmp_path, monkeypatch, "par_budget", parallelism=4,
        threshold_full_sweep_max_passes=5,
    )
    try:
        assert telemetry["leaf_passes"] == 5
        assert telemetry["stop_reason"] == "pass_budget_exhausted"
        assert telemetry["prefetch_submitted"] <= 5
        assert len([n for n in nodes if n.depth == 0]) == 5
    finally:
        instance.shutdown()


def test_parallel_failure_falls_back_to_inline_rescue_in_order(tmp_path, monkeypatch):
    instance = _engine(
        tmp_path, "par_fail", threshold_full_sweep_parallelism=3,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=40,
    )
    failed_once = {"done": False}

    def run_request(request, deadline=None):
        if "fact-2 " in request["text"] and not failed_once["done"]:
            failed_once["done"] = True
            raise RuntimeError("provider exploded")
        return _first_word_summary(request)

    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    try:
        instance.compress(_sweep_messages(8), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        nodes = sorted(instance._dag.get_session_nodes("test-session"), key=lambda n: n.node_id)
        # Non-retry-worthy error after two persisted passes stops cleanly.
        assert telemetry["stop_reason"] == "leaf_summary_error"
        assert [n.summary for n in nodes] == ["summary of fact-0", "summary of fact-1"]
    finally:
        instance.shutdown()


def test_parallel_workers_inherit_contextvars_and_host_aux_scope(tmp_path, monkeypatch):
    import contextvars
    import sys
    import types

    marker = contextvars.ContextVar("marker", default="unset")
    seen = []
    local = threading.local()
    fake_aux = types.ModuleType("agent.auxiliary_client")
    fake_aux._aux_progress = local
    fake_aux._aux_stream_deadline = threading.local()
    fake_aux._aux_interrupt_protection = threading.local()

    import contextlib

    @contextlib.contextmanager
    def aux_progress_hook(hook):
        previous = getattr(local, "hook", None)
        local.hook = hook
        try:
            yield
        finally:
            local.hook = previous

    fake_aux.aux_progress_hook = aux_progress_hook
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", fake_aux)

    instance = _engine(
        tmp_path, "par_ctx", threshold_full_sweep_parallelism=3,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=40,
    )

    def host_hook():
        return None

    def run_request(request, deadline=None):
        seen.append((
            threading.current_thread().name,
            marker.get(),
            getattr(local, "hook", None) is host_hook,
        ))
        return _first_word_summary(request)

    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    token = marker.set("from-host")
    local.hook = host_hook
    try:
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        worker_rows = [row for row in seen if row[0].startswith("lcm-sweep-leaf")]
        assert worker_rows
        assert all(row[1] == "from-host" and row[2] for row in worker_rows)
    finally:
        marker.reset(token)
        local.hook = None
        instance.shutdown()


# -- active-token target ------------------------------------------------------------


def test_active_target_stops_leaf_passes_early(tmp_path, monkeypatch):
    messages = _sweep_messages(12, words=200)
    total = count_messages_tokens(messages)
    target = total // 2
    instance = _engine(
        tmp_path, "active_target", threshold_full_sweep_target_tokens=target,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=40,
    )
    monkeypatch.setattr(
        instance, "_run_leaf_summary_request",
        lambda request, deadline=None: ("tiny", 1),
    )
    try:
        instance.compress(messages, current_tokens=total)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["stop_reason"] == "active_target_reached"
        assert telemetry["status"] == "completed"
        assert 0 < telemetry["leaf_passes"] < 12
        assert telemetry["tokens_after"] <= target + 300
        assert telemetry["active_target_tokens"] == target
    finally:
        instance.shutdown()


def test_parallel_active_target_does_not_overspend(tmp_path, monkeypatch):
    messages = _sweep_messages(16, words=200)
    total = count_messages_tokens(messages)
    target = int(total * 0.75)
    instance = _engine(
        tmp_path, "par_target", threshold_full_sweep_target_tokens=target,
        threshold_full_sweep_parallelism=8, threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=40,
    )
    monkeypatch.setattr(
        instance, "_run_leaf_summary_request",
        lambda request, deadline=None: ("tiny", 1),
    )
    try:
        instance.compress(messages, current_tokens=total)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["stop_reason"] == "active_target_reached"
        # Look-ahead stops once planned chunks are expected to reach the target.
        assert telemetry["prefetch_submitted"] <= telemetry["leaf_passes"] + 1
    finally:
        instance.shutdown()
