"""Threshold full sweep: configurable budget, deadline-safe calls, parallel leaves."""

from __future__ import annotations

import os
import threading
import time

import pytest

import hermes_lcm.compaction as compaction_module
import hermes_lcm.engine as engine_module
import hermes_lcm.escalation as escalation_module
import hermes_lcm.tools as lcm_tools
from hermes_lcm.config import LCMConfig, hermes_compression_route_is_openai_codex
from hermes_lcm.engine import LCMEngine
from hermes_lcm.escalation import (
    SummaryCircuitBreaker,
    SummaryDeadlineExhausted,
    SummaryRoutesUnavailable,
    SummarySpendGuard,
    _deadline_call_timeout,
    summarize_with_escalation,
)
from hermes_lcm.sweep_prefetch import (
    LeafSummaryPrefetcher,
    sweep_call_scope,
    sweep_stream_deadline,
)
from hermes_lcm.tokens import count_message_tokens, count_messages_tokens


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

    def run_request(request, deadline=None, stop_check=None):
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
    oldest_running = threading.Event()
    oldest_done = threading.Event()
    later_started_while_oldest_ran = threading.Event()

    def run_request(request, deadline=None, stop_check=None):
        label = request["text"].split()[1]
        with lock:
            started.append(label)
        if label == "fact-0":
            oldest_running.set()
            # Hold the oldest chunk until a chunk two places later has started.
            later_started_while_oldest_ran.wait(timeout=10)
            oldest_done.set()
        elif label == "fact-1":
            # Don't let this worker race ahead before fact-0 is underway.
            oldest_running.wait(timeout=10)
        elif label == "fact-2" and oldest_running.is_set() and not oldest_done.is_set():
            later_started_while_oldest_ran.set()
        return _first_word_summary(request)

    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    try:
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        # With 2 workers, fact-2 can only run while fact-0 is held if the
        # worker freed by fact-1 picked it up without waiting for fact-0.
        assert later_started_while_oldest_ran.is_set()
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

    def run_request(request, deadline=None, stop_check=None):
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

    def run_request(request, deadline=None, stop_check=None):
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
        lambda request, deadline=None, stop_check=None: ("tiny", 1),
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
        lambda request, deadline=None, stop_check=None: ("tiny", 1),
    )
    try:
        instance.compress(messages, current_tokens=total)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["stop_reason"] == "active_target_reached"
        # Look-ahead stops once planned chunks are expected to reach the target.
        assert telemetry["prefetch_submitted"] <= telemetry["leaf_passes"] + 1
    finally:
        instance.shutdown()


# -- review round 1 regressions ------------------------------------------------------


def _counting_engine(tmp_path, name, behaviour, **overrides):
    """Engine whose every started summary call goes through ``behaviour``."""
    settings = dict(
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=40,
    )
    settings.update(overrides)
    instance = _engine(tmp_path, name, **settings)
    started = []
    lock = threading.Lock()

    def run_request(request, deadline=None, stop_check=None):
        label = request["text"].split()[1]
        with lock:
            started.append(label)
        return behaviour(label, request, len(started))

    monkeypatch_target = instance
    return instance, started, run_request, monkeypatch_target


def test_worker_deadline_exhaustion_stops_promptly_without_spinning(tmp_path, monkeypatch):
    def behaviour(label, request, count):
        if label == "fact-0":
            raise SummaryDeadlineExhausted("too late for this call")
        return _first_word_summary(request)

    instance, started, run_request, _ = _counting_engine(
        tmp_path, "worker_deadline", behaviour, threshold_full_sweep_parallelism=2,
        threshold_full_sweep_max_seconds=60.0,
    )
    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    try:
        t0 = time.monotonic()
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        elapsed = time.monotonic() - t0
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["stop_reason"] == "time_budget_exhausted"
        assert telemetry["leaf_passes"] == 0
        assert elapsed < 5.0
        assert instance.get_status()["last_compression_noop_reason"] == (
            "threshold full sweep time budget exhausted"
        )
    finally:
        instance.shutdown()


def _two_message_chunks(instance, monkeypatch):
    """Size leaf chunks to two sweep messages (rescue can still shrink to one)."""
    per_message = count_message_tokens(_sweep_messages(1)[1])
    instance._config.leaf_chunk_tokens = per_message * 2


def test_worker_timeout_goes_to_inline_rescue_not_a_wait_loop(tmp_path, monkeypatch):
    def behaviour(label, request, count):
        if label == "fact-0" and "fact-1" in request["text"]:
            raise TimeoutError("provider read timed out")
        return _first_word_summary(request)

    instance, started, run_request, _ = _counting_engine(
        tmp_path, "worker_timeout", behaviour, threshold_full_sweep_parallelism=2,
    )
    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    _two_message_chunks(instance, monkeypatch)
    try:
        t0 = time.monotonic()
        instance.compress(_sweep_messages(8), current_tokens=10_000)
        assert time.monotonic() - t0 < 5.0
        nodes = sorted(instance._dag.get_session_nodes("test-session"), key=lambda n: n.node_id)
        # The failed two-message chunk was rescued inline with its oldest message.
        assert nodes[0].summary == "summary of fact-0"
        firsts = [min(n.source_ids) for n in nodes]
        assert firsts == sorted(firsts) and len(set(firsts)) == len(firsts)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["prefetch_wasted"] >= 1
    finally:
        instance.shutdown()


def test_started_calls_never_exceed_pass_budget_with_rescue(tmp_path, monkeypatch):
    """Neon round 1: max_passes=3, parallelism=2, a retry-worthy failure used to spend 5."""
    def behaviour(label, request, count):
        if label == "fact-0" and "fact-1" in request["text"]:
            raise TimeoutError("provider read timed out")
        return _first_word_summary(request)

    instance, started, run_request, _ = _counting_engine(
        tmp_path, "budget_rescue", behaviour, threshold_full_sweep_parallelism=2,
        threshold_full_sweep_max_passes=3,
    )
    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    _two_message_chunks(instance, monkeypatch)
    try:
        instance.compress(_sweep_messages(12), current_tokens=10_000)
        time.sleep(0.2)  # let any orphan finish so it would be counted
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert len(started) <= 3
        assert telemetry["stop_reason"] == "pass_budget_exhausted"
        assert telemetry["leaf_passes"] + telemetry["prefetch_wasted"] <= 3
    finally:
        instance.shutdown()


def _fake_aux_with_protection(monkeypatch):
    """Minimal agent.auxiliary_client: interrupt protection + cancellation type."""
    import contextlib
    import sys
    import types

    protection = threading.local()
    fake_aux = types.ModuleType("agent.auxiliary_client")
    fake_aux._aux_progress = threading.local()
    fake_aux._aux_stream_deadline = threading.local()
    fake_aux._aux_interrupt_protection = protection

    class AuxiliaryExplicitCancellation(BaseException):
        pass

    @contextlib.contextmanager
    def aux_interrupt_protection(active=True, cancel_check=None, cancel_event=None):
        previous = getattr(protection, "cancel_check", None)
        if cancel_check is not None:
            protection.cancel_check = cancel_check
        try:
            yield
        finally:
            protection.cancel_check = previous

    fake_aux.AuxiliaryExplicitCancellation = AuxiliaryExplicitCancellation
    fake_aux.aux_interrupt_protection = aux_interrupt_protection
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", fake_aux)
    return fake_aux, protection


def _streaming_call(protection, cancellation, seconds=2.0):
    """Behave like Hermes streaming: poll the explicit-cancel check per chunk."""
    for _ in range(int(seconds / 0.01)):
        check = getattr(protection, "cancel_check", None)
        if check is not None and check():
            raise cancellation()
        time.sleep(0.01)
    return "streamed summary"


def test_close_cancels_running_worker_and_queued_work_never_starts(tmp_path, monkeypatch):
    fake_aux, protection = _fake_aux_with_protection(monkeypatch)
    instance = _engine(
        tmp_path, "close_cancel", threshold_full_sweep_parallelism=2,
        # max_passes 3: with 2 the sweep keeps one call back for rescue and
        # runs sequentially. The third chunk stays unsubmitted (rescue reserve).
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=3,
    )
    started = []
    cancelled_seen = threading.Event()

    def fake_summary(**kwargs):
        label = kwargs["text"].split()[1]
        started.append(label)
        if label == "fact-0":
            time.sleep(0.1)  # let the second worker start its chunk
            raise ValueError("fatal, not retry-worthy")
        try:
            return _streaming_call(protection, fake_aux.AuxiliaryExplicitCancellation), 1
        except fake_aux.AuxiliaryExplicitCancellation:
            cancelled_seen.set()
            raise

    monkeypatch.setattr(engine_module, "summarize_with_escalation", fake_summary)
    try:
        with pytest.raises(ValueError):
            instance.compress(_sweep_messages(8), current_tokens=10_000)
        # compress() raised; the still-running worker is stopped at its next chunk.
        assert cancelled_seen.wait(2.0)
        time.sleep(0.1)
        assert set(started[:2]) == {"fact-0", "fact-1"}
        assert len(started) == 2  # queued work never started
    finally:
        instance.shutdown()


def test_streaming_call_stopped_at_sweep_deadline_is_clean_not_a_failure(tmp_path, monkeypatch):
    """Neon round 2: a stream cut at the sweep deadline must not reach Hermes' fallback path."""
    fake_aux, protection = _fake_aux_with_protection(monkeypatch)
    calls = []

    def fake_call_llm_for_summary(prompt, max_tokens, model="", timeout=None):
        calls.append(model)
        # Hermes turns an explicit cancel into this BaseException; a provider
        # timeout would have been an Exception routed to fallbacks instead.
        return _streaming_call(protection, fake_aux.AuxiliaryExplicitCancellation, seconds=5.0)

    monkeypatch.setattr(escalation_module, "_call_llm_for_summary", fake_call_llm_for_summary)
    breaker = SummaryCircuitBreaker(failure_threshold=1, cooldown_seconds=300)
    instance = _engine(
        tmp_path, "deadline_stream", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_seconds=0.3, summary_fallback_models=["fallback-a"],
    )
    instance._summary_circuit_breaker = breaker
    try:
        t0 = time.monotonic()
        instance.compress(_sweep_messages(4), current_tokens=10_000)
        assert time.monotonic() - t0 < 2.0
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["stop_reason"] == "time_budget_exhausted"
        assert calls == [""]  # no fallback model, no L2
        assert breaker.allows("") and breaker.allows("fallback-a")
        assert instance._dag.count_degraded_nodes("test-session") == 0
    finally:
        instance.shutdown()


def test_open_circuit_stops_sweep_instead_of_writing_l3_nodes(tmp_path, monkeypatch):
    monkeypatch.setattr(escalation_module, "_call_llm_for_summary", lambda *a, **k: "never")
    breaker = SummaryCircuitBreaker(failure_threshold=1, cooldown_seconds=300)
    breaker.record_failure("")
    instance = _engine(tmp_path, "open_circuit", threshold_full_sweep_min_call_seconds=0)
    instance._summary_circuit_breaker = breaker
    try:
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["stop_reason"] == "summary_routes_unavailable"
        assert instance._dag.get_session_nodes("test-session") == []
    finally:
        instance.shutdown()


def test_sweep_workers_are_daemon_threads(tmp_path, monkeypatch):
    seen = []

    def run_request(request, deadline=None, stop_check=None):
        seen.append(threading.current_thread().daemon)
        return _first_word_summary(request)

    instance = _engine(
        tmp_path, "daemon", threshold_full_sweep_parallelism=2,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=40,
    )
    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    try:
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        assert seen and all(seen)
    finally:
        instance.shutdown()


def test_sweep_stream_deadline_caps_host_deadline(monkeypatch):
    import contextlib
    import sys
    import types

    local = threading.local()
    fake_aux = types.ModuleType("agent.auxiliary_client")
    fake_aux._aux_stream_deadline = local

    @contextlib.contextmanager
    def aux_stream_deadline(deadline):
        previous = getattr(local, "value", None)
        local.value = deadline
        try:
            yield
        finally:
            local.value = previous

    fake_aux.aux_stream_deadline = aux_stream_deadline
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", fake_aux)
    local.value = 1_000.0
    with sweep_stream_deadline(100.0):
        assert local.value() == 100.0
    assert local.value == 1_000.0
    local.value = lambda: 50.0
    with sweep_stream_deadline(100.0):
        assert local.value() == 50.0
    local.value = None
    with sweep_stream_deadline(100.0):
        assert local.value() == 100.0


def test_min_call_floor_never_exceeds_call_timeout_or_sweep_budget(tmp_path, monkeypatch):
    with monkeypatch.context() as frozen:
        frozen.setattr(escalation_module.time, "monotonic", lambda: 0.0)
        # 25s left, 15s per-call timeout, 30s floor: the call fits its own timeout.
        assert _deadline_call_timeout(15.0, 25.0, 30.0) == 15.0
        with pytest.raises(SummaryDeadlineExhausted):
            _deadline_call_timeout(60.0, 25.0, 30.0)

    # Real clock from here on.
    short_budget = _engine(
        tmp_path, "short_budget", threshold_full_sweep_max_seconds=20.0,
        threshold_full_sweep_min_call_seconds=30.0,
    )
    short_timeout = _engine(
        tmp_path, "short_timeout", threshold_full_sweep_max_seconds=25.0,
        threshold_full_sweep_min_call_seconds=30.0, summary_timeout_ms=15_000,
    )
    try:
        assert short_budget._threshold_sweep_min_call_seconds() == 0.0
        assert short_timeout._threshold_sweep_min_call_seconds() == 15.0
        for instance in (short_budget, short_timeout):
            monkeypatch.setattr(
                instance, "_run_leaf_summary_request",
                lambda request, deadline=None, stop_check=None: _first_word_summary(request),
            )
            instance.compress(_sweep_messages(4), current_tokens=10_000)
            assert instance.get_status()["threshold_full_sweep"]["leaf_passes"] >= 1
    finally:
        short_budget.shutdown()
        short_timeout.shutdown()


def test_deadline_refusal_leaves_breaker_and_spend_guard_untouched(monkeypatch):
    breaker = SummaryCircuitBreaker(failure_threshold=1, cooldown_seconds=300)
    guard = SummarySpendGuard(max_calls=1, window_seconds=600.0)
    monkeypatch.setattr(escalation_module, "_call_llm_for_summary", lambda *a, **k: "x")
    with pytest.raises(SummaryDeadlineExhausted):
        summarize_with_escalation(
            text="source " * 200, source_tokens=400, token_budget=100,
            fallback_models=["fallback-a"], circuit_breaker=breaker, spend_guard=guard,
            deadline=time.monotonic() + 1.0, min_call_seconds=30.0,
        )
    assert breaker.allows("") and breaker.allows("fallback-a")
    assert guard.allows()


def test_codex_summary_route_forces_sequential_sweep(tmp_path, monkeypatch):

    monkeypatch.setattr(
        compaction_module, "hermes_compression_route_is_openai_codex", lambda model: True
    )
    instance = _engine(
        tmp_path, "codex_seq", threshold_full_sweep_parallelism=4,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=40,
    )
    names = []

    def run_request(request, deadline=None, stop_check=None):
        names.append(threading.current_thread().name)
        return _first_word_summary(request)

    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    try:
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["parallelism"] == 1
        assert not any(name.startswith("lcm-sweep-leaf") for name in names)
    finally:
        instance.shutdown()


def test_plan_drops_surplus_and_stale_entries():
    prefetcher = LeafSummaryPrefetcher(
        workers=1, summarize=lambda request, stop_check: time.sleep(0.2)
    )
    messages = [{"role": "user", "content": f"m{i}"} for i in range(6)]
    try:
        prefetcher.plan(
            messages, select=lambda rest, position: rest[:1],
            prepare=lambda chunk: ((id(chunk[0]),), {"text": "x"}),
            max_chunks=4, can_submit=lambda: True,
        )
        assert prefetcher.pending() == 4
        # Look-ahead shrinks to two chunks: the two surplus ones are dropped.
        prefetcher.plan(
            messages, select=lambda rest, position: rest[:1],
            prepare=lambda chunk: ((id(chunk[0]),), {"text": "x"}),
            max_chunks=2, can_submit=lambda: True,
        )
        assert prefetcher.pending() == 2
        # Message 1 vanished (replayed scaffold dropped): its plan is stale.
        remaining = [messages[0]] + messages[2:]
        prefetcher.plan(
            remaining, select=lambda rest, position: rest[:1],
            prepare=lambda chunk: ((id(chunk[0]),), {"text": "x"}),
            max_chunks=2, can_submit=lambda: True,
        )
        assert set(prefetcher._plan) == {id(messages[0]), id(messages[2])}
    finally:
        prefetcher.close()


@pytest.mark.parametrize(
    ("summary_model", "cfg", "expected"),
    [
        ("", {"model": {"provider": "cli-proxy"}, "auxiliary": {"compression": {"provider": "cli-proxy"}}}, False),
        ("openai-codex/gpt-6", {}, True),
        ("", {"auxiliary": {"compression": {"provider": "openai-codex"}}}, True),
        ("", {"auxiliary": {"compression": {"provider": "custom", "api_mode": "codex_responses"}}}, True),
        ("", {"auxiliary": {"compression": {"provider": "auto"}}, "model": {"provider": "openai-codex"}}, True),
        ("", {"model": {"provider": "openai-codex"}}, True),
        (
            "",
            {
                "model": {"provider": "cli-proxy"},
                "auxiliary": {"compression": {
                    "provider": "cli-proxy",
                    "fallback_chain": [{"provider": "openai-codex", "model": "gpt"}],
                }},
            },
            True,
        ),
        (
            "",
            {
                "model": {"provider": "cli-proxy"},
                "auxiliary": {"compression": {"provider": "auto"}},
                "fallback_providers": [{"provider": "openai-codex", "model": "gpt"}],
            },
            True,
        ),
        (
            "",
            {
                # Explicit task provider: Hermes does not walk the main fallback chain.
                "model": {"provider": "cli-proxy"},
                "auxiliary": {"compression": {"provider": "cli-proxy"}},
                "fallback_providers": [{"provider": "openai-codex", "model": "gpt"}],
            },
            False,
        ),
    ],
)
def test_codex_route_detector(summary_model, cfg, expected):
    assert hermes_compression_route_is_openai_codex(
        summary_model, cfg, runtime_main_provider="", runtime_main_api_mode=""
    ) is expected


def test_codex_route_detector_live_model_switch_named_providers_and_override(monkeypatch):
    import hermes_lcm.model_routing as routing

    detect = hermes_compression_route_is_openai_codex
    cli_proxy = {
        "model": {"provider": "cli-proxy"},
        "auxiliary": {"compression": {"provider": "auto"}},
    }
    # Live /model switch to Codex, or to a Responses-API custom endpoint.
    assert detect("", cli_proxy, runtime_main_provider="openai-codex", runtime_main_api_mode="")
    assert detect("", cli_proxy, runtime_main_provider="custom", runtime_main_api_mode="codex_responses")
    # Named custom provider speaking the Responses API (alias spelling).
    named = {
        "model": {"provider": "cli-proxy"},
        "auxiliary": {"compression": {"provider": "my-gw"}},
        "custom_providers": [{"name": "my-gw", "api_mode": "openai-responses"}],
    }
    assert detect("", named, runtime_main_provider="", runtime_main_api_mode="")
    # An LCM summary_model override that LCM itself splits off routes away
    # from a Codex task provider...
    monkeypatch.setattr(routing, "_provider_route_is_resolvable", lambda p: p == "fast-gw")
    override = {
        "model": {"provider": "cli-proxy"},
        "auxiliary": {"compression": {"provider": "openai-codex"}},
    }
    assert not detect("fast-gw/m", override, runtime_main_provider="", runtime_main_api_mode="")
    # ...but a model-only override keeps the Codex task provider,
    assert detect("anthropic/claude", override, runtime_main_provider="", runtime_main_api_mode="")
    # and the task api_mode still applies to an override provider.
    responses_task = {
        "model": {"provider": "cli-proxy"},
        "auxiliary": {"compression": {"provider": "cli-proxy", "api_mode": "codex_responses"}},
    }
    assert detect("fast-gw/m", responses_task, runtime_main_provider="", runtime_main_api_mode="")


def test_extraction_runs_under_sweep_scope_and_is_skipped_when_no_call_fits(tmp_path, monkeypatch):

    scoped = []
    real_scope = sweep_call_scope

    def recording_scope(deadline, stop_check=None):
        scoped.append(deadline)
        return real_scope(deadline, stop_check)

    monkeypatch.setattr(engine_module, "sweep_call_scope", recording_scope)
    calls = []
    monkeypatch.setattr(
        engine_module, "extract_before_compaction",
        lambda **kwargs: calls.append(kwargs["timeout"]),
    )
    instance = _engine(
        tmp_path, "extraction", threshold_full_sweep_min_call_seconds=0,
        extraction_enabled=True,
    )
    monkeypatch.setattr(
        instance, "_run_leaf_summary_request",
        lambda request, deadline=None, stop_check=None: _first_word_summary(request),
    )
    try:
        instance.compress(_sweep_messages(4), current_tokens=10_000)
        assert calls, "extraction ran"
        assert scoped and all(isinstance(value, float) for value in scoped)
    finally:
        instance.shutdown()

    # No call fits the remaining budget: extraction is skipped, not started.
    calls.clear()
    clock = {"now": 0.0}
    monkeypatch.setattr(compaction_module.time, "monotonic", lambda: clock["now"])
    skip = _engine(
        tmp_path, "extraction_skip", threshold_full_sweep_min_call_seconds=30.0,
        threshold_full_sweep_max_seconds=100.0, extraction_enabled=True,
    )

    def slow_summary(request, deadline=None, stop_check=None):
        clock["now"] += 80.0  # leaves 20s, below the 30s floor
        return _first_word_summary(request)

    monkeypatch.setattr(skip, "_run_leaf_summary_request", slow_summary)
    try:
        skip.compress(_sweep_messages(6), current_tokens=10_000)
        assert len(calls) == 1  # only before the first (fitting) call
        assert skip.get_status()["threshold_full_sweep"]["stop_reason"] == "time_budget_exhausted"
    finally:
        skip.shutdown()


def test_mid_sweep_routes_unavailable_reports_partial(tmp_path, monkeypatch):
    calls = {"n": 0}

    def run_request(request, deadline=None, stop_check=None):
        calls["n"] += 1
        if calls["n"] >= 3:
            raise SummaryRoutesUnavailable("summary spend guard active")
        return _first_word_summary(request)

    instance = _engine(tmp_path, "routes_mid", threshold_full_sweep_min_call_seconds=0)
    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    try:
        instance.compress(_sweep_messages(8), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["leaf_passes"] == 2
        assert telemetry["stop_reason"] == "summary_routes_unavailable"
        assert telemetry["status"] == "partial"
        assert instance._dag.count_degraded_nodes("test-session") == 0
    finally:
        instance.shutdown()


def test_spend_guard_refusal_raises_routes_unavailable_only_with_deadline(monkeypatch):
    monkeypatch.setattr(escalation_module, "_call_llm_for_summary", lambda *a, **k: "x")
    guard = SummarySpendGuard(max_calls=1, window_seconds=600.0)
    assert guard.try_record_call()
    with pytest.raises(SummaryRoutesUnavailable):
        summarize_with_escalation(
            text="source " * 200, source_tokens=400, token_budget=100,
            spend_guard=guard, deadline=time.monotonic() + 100, min_call_seconds=0,
        )
    # Without a deadline (ordinary compaction) the L3 fallback is kept.
    _summary, level = summarize_with_escalation(
        text="source " * 2000, source_tokens=4000, token_budget=100, spend_guard=guard,
    )
    assert level == 3


def test_outer_cancel_event_does_not_hide_sweep_deadline_stop(monkeypatch):
    fake_aux, protection = _fake_aux_with_protection(monkeypatch)
    host_event = threading.Event()
    protection.cancel_event = host_event
    with pytest.raises(SummaryDeadlineExhausted):
        with sweep_call_scope(time.monotonic() + 0.1):
            assert getattr(protection, "cancel_event", None) is None
            _streaming_call(protection, fake_aux.AuxiliaryExplicitCancellation, seconds=2.0)
    assert protection.cancel_event is host_event
    # A real host cancel is re-raised unchanged, not turned into a sweep stop.
    host_event.set()
    with pytest.raises(fake_aux.AuxiliaryExplicitCancellation):
        with sweep_call_scope(time.monotonic() + 10):
            _streaming_call(protection, fake_aux.AuxiliaryExplicitCancellation, seconds=2.0)


def test_sequential_rescue_attempts_count_against_pass_budget(tmp_path, monkeypatch):
    started = []

    def run_request(request, deadline=None, stop_check=None):
        started.append(request["message_count"])
        if request["message_count"] > 1:
            raise TimeoutError("provider read timed out")
        return _first_word_summary(request)

    instance = _engine(
        tmp_path, "seq_rescue_budget", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=3,
    )
    _two_message_chunks(instance, monkeypatch)
    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    try:
        instance.compress(_sweep_messages(12), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert len(started) <= 3
        assert telemetry["stop_reason"] == "pass_budget_exhausted"
        assert telemetry["leaf_passes"] + telemetry["prefetch_wasted"] <= 3
    finally:
        instance.shutdown()


def test_non_retry_worthy_error_with_full_lookahead_is_leaf_error_not_budget(tmp_path, monkeypatch):
    """Neon round 4: a fatal error must not be reported as pass_budget_exhausted."""
    def run_request(request, deadline=None, stop_check=None):
        if "fact-1 " in request["text"]:
            raise ValueError("fatal provider response")
        return _first_word_summary(request)

    instance = _engine(
        tmp_path, "fatal_full_lookahead", threshold_full_sweep_parallelism=2,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=4,
    )
    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    try:
        instance.compress(_sweep_messages(10), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["leaf_passes"] == 1
        assert telemetry["stop_reason"] == "leaf_summary_error"
        assert telemetry["budget_exhausted"] is False
    finally:
        instance.shutdown()


def test_budget_capped_rescue_on_first_pass_stops_cleanly(tmp_path, monkeypatch):
    def run_request(request, deadline=None, stop_check=None):
        raise TimeoutError("provider read timed out")

    instance = _engine(
        tmp_path, "capped_first", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=1,
    )
    _two_message_chunks(instance, monkeypatch)
    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    try:
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["stop_reason"] == "pass_budget_exhausted"
        assert instance.get_status()["last_compression_status"] != "error"
    finally:
        instance.shutdown()


def test_old_host_without_cancel_check_keeps_host_cancel_event(monkeypatch):
    import contextlib
    import sys
    import types

    protection = threading.local()
    fake_aux = types.ModuleType("agent.auxiliary_client")
    fake_aux._aux_interrupt_protection = protection
    fake_aux._aux_stream_deadline = threading.local()

    @contextlib.contextmanager
    def aux_interrupt_protection(active=True):  # no cancel_check / cancel_event
        yield

    fake_aux.aux_interrupt_protection = aux_interrupt_protection
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", fake_aux)
    host_event = threading.Event()
    protection.cancel_event = host_event
    with sweep_call_scope(time.monotonic() + 10):
        assert protection.cancel_event is host_event
    assert protection.cancel_event is host_event


def test_parallel_rescue_exhaustion_with_budget_left_is_leaf_error(tmp_path, monkeypatch):
    """Neon round 5 repro: prefetch fails, 2 inline attempts fail, budget unused."""
    def run_request(request, deadline=None, stop_check=None):
        if "fact-4 " in request["text"] or request["text"].split()[1] == "fact-4":
            raise TimeoutError("provider read timed out")
        return _first_word_summary(request)

    instance = _engine(
        tmp_path, "rescue_exhaust", threshold_full_sweep_parallelism=2,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=12,
    )
    instance._config.leaf_chunk_tokens = count_message_tokens(_sweep_messages(1)[1]) * 4
    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    try:
        instance.compress(_sweep_messages(16), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["leaf_passes"] == 1
        assert telemetry["stop_reason"] == "leaf_summary_error"
        assert telemetry["budget_exhausted"] is False
    finally:
        instance.shutdown()

    # Same failure on the first pass is a real error, not a silent noop.
    first = _engine(
        tmp_path, "rescue_exhaust_first", threshold_full_sweep_parallelism=2,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=12,
    )
    first._config.leaf_chunk_tokens = count_message_tokens(_sweep_messages(1)[1]) * 4
    monkeypatch.setattr(
        first, "_run_leaf_summary_request",
        lambda request, deadline=None, stop_check=None: (_ for _ in ()).throw(
            TimeoutError("provider read timed out")
        ),
    )
    try:
        with pytest.raises(TimeoutError):
            first.compress(_sweep_messages(16), current_tokens=10_000)
        assert first.get_status()["last_compression_status"] == "error"
    finally:
        first.shutdown()
