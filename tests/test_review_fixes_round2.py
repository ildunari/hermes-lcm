"""Regressions for Neon's round-1 review of PR #14 (b86deda).

Each test names the review item it covers ("Neon R1 #N"). Sol Medium #6
(degraded repair from a partial source set) is covered at the end.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

import hermes_lcm.compaction as compaction_module
import hermes_lcm.engine as engine_module
from hermes_lcm.config import ENV_FIELD_SPECS, LCMConfig
from hermes_lcm.tokens import count_message_tokens, count_messages_tokens, count_tokens

from .test_review_fixes_sweep import _HostAbort, _idle_engine, _idle_messages, _leaf_nodes
from .test_threshold_sweep_budget import _engine, _first_word_summary, _sweep_messages


def _first_label(request) -> str:
    return request["text"].split()[1]


# -- Neon R1 #1: covered-prefix detection beyond the old 256/320 lookback -------------


def test_retry_after_abort_past_320_compacted_messages_wastes_no_call(tmp_path):
    """400 messages, abort after 9 chunks x 40 = 360 compacted rows."""
    instance = _engine(
        tmp_path, "long_prefix", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=40,
    )
    messages = _sweep_messages(400)
    per_message = max(count_message_tokens(m) for m in messages[1:401])
    instance._config.leaf_chunk_tokens = per_message * 40
    calls = []

    def run_request(request, deadline=None, stop_check=None):
        calls.append((_first_label(request), request["message_count"]))
        if len(calls) == 10:
            raise _HostAbort()
        return _first_word_summary(request)

    instance._run_leaf_summary_request = run_request
    try:
        with pytest.raises(_HostAbort):
            instance.compress(messages, current_tokens=10_000)
        compacted_rows = sum(len(n.source_ids) for n in _leaf_nodes(instance))
        assert compacted_rows > 320, compacted_rows
        calls.clear()

        out = instance.compress(messages, current_tokens=10_000)
        status = instance.get_status()
        assert status["last_compression_status"] == "compacted", status["last_compression_noop_reason"]
        assert calls, "the retry must summarize the uncompacted remainder"
        # No call re-summarizes an already compacted message.
        first_new = int(calls[0][0].split("-")[1])
        assert first_new == compacted_rows, calls[:2]
        assert len(out) < len(messages)
        nodes = _leaf_nodes(instance)
        covered = [sid for n in nodes for sid in n.source_ids]
        assert all(n.source_ids for n in nodes)
        assert len(covered) == len(set(covered))
    finally:
        instance.shutdown()


# -- Neon R1 #2: sweep window skip survives a stop at/after the deadline ---------------


def test_back_to_back_sweeps_after_deadline_stop_are_skipped(tmp_path, monkeypatch):
    clock = {"now": 3_000.0}
    monkeypatch.setattr(compaction_module.time, "monotonic", lambda: clock["now"])
    instance = _engine(
        tmp_path, "deadline_stack", threshold_full_sweep_max_seconds=120.0,
        threshold_full_sweep_min_call_seconds=30.0, threshold_full_sweep_max_passes=40,
    )
    calls = []

    def slow_summary(request, deadline=None, stop_check=None):
        calls.append(clock["now"])
        clock["now"] += 45.0  # 3 calls end at +135s, past the 120s deadline
        return _first_word_summary(request)

    monkeypatch.setattr(instance, "_run_leaf_summary_request", slow_summary)
    started = clock["now"]
    stops = []
    try:
        messages = _sweep_messages(40)
        for _ in range(3):
            messages = instance.compress(messages, current_tokens=500_000)
            stops.append(instance.get_status()["threshold_full_sweep"]["stop_reason"])
        assert clock["now"] - started >= 120.0  # pass 1 really ended past its deadline
        assert stops == [
            "time_budget_exhausted", "sweep_window_exhausted", "sweep_window_exhausted",
        ]
        assert len(calls) == 3
        # After the cooldown a later turn gets a fresh budget again.
        clock["now"] += 31.0
        before = len(calls)
        instance.compress(messages, current_tokens=500_000)
        assert len(calls) > before
    finally:
        instance.shutdown()


def test_sweep_skip_cooldown_never_exceeds_the_sweep_budget(tmp_path, monkeypatch):
    clock = {"now": 8_000.0}
    monkeypatch.setattr(compaction_module.time, "monotonic", lambda: clock["now"])
    instance = _engine(
        tmp_path, "short_budget", threshold_full_sweep_max_seconds=10.0,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=40,
    )

    def summary(request, deadline=None, stop_check=None):
        clock["now"] += 6.0
        return _first_word_summary(request)

    monkeypatch.setattr(instance, "_run_leaf_summary_request", summary)
    try:
        instance.compress(_sweep_messages(20), current_tokens=500_000)
        assert instance.get_status()["threshold_full_sweep"]["stop_reason"] == "time_budget_exhausted"
        window = instance._threshold_sweep_window
        assert window["skip_until"] - clock["now"] <= 10.0
    finally:
        instance.shutdown()


# -- Neon R1 #3: inline budget guard reclaims unstarted queued chunks -------------------


def test_parallel_chunk0_double_failure_reclaims_queued_chunks(tmp_path):
    """p=6, M=12: chunk 0 fails twice (4->3 msgs), succeeds at 2 msgs, tail still queued.

    Iteration 1 ends with leaf_passes=1, inline_spent=1, wasted=1 and 9
    pending prefetches: the whole budget of 12. The chunk-0 remainder then
    needs one inline call; before the fix the sweep stopped right there with
    pass_budget_exhausted and discarded every prefetched summary.
    """
    lock = threading.Lock()
    started = []
    release = threading.Event()

    def run_request(request, deadline=None, stop_check=None):
        label = _first_label(request)
        index = int(label.split("-")[1])
        with lock:
            started.append((label, request["message_count"]))
        if index == 0 and request["message_count"] > 2:
            if request["message_count"] == 4:
                time.sleep(0.1)  # prefetched: let the look-ahead fill first
            raise TimeoutError("provider read timed out")
        if index == 2:
            release.set()  # the remainder of chunk 0 got its inline call
        elif index == 4:
            time.sleep(0.3)  # frees the slot the inline rescue waits for
        elif index > 4:
            release.wait(1.0)  # younger chunks hold their workers: the tail stays queued
        return _first_word_summary(request)

    instance = _engine(
        tmp_path, "double_fail", threshold_full_sweep_parallelism=6,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=12,
    )
    messages = _sweep_messages(60)
    per_message = max(count_message_tokens(m) for m in messages[1:61])
    instance._config.leaf_chunk_tokens = per_message * 4
    instance._run_leaf_summary_request = run_request
    try:
        instance.compress(messages, current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        nodes = _leaf_nodes(instance)
        assert ("fact-0", 4) in started and ("fact-0", 3) in started
        assert release.is_set(), (started, telemetry)
        assert [n.summary for n in nodes[:3]] == [
            "summary of fact-0 fact-1",
            "summary of fact-2 fact-3",
            "summary of fact-4 fact-5 fact-6 fact-7",
        ]
        # Before: the sweep stopped at leaf_passes=1 and discarded 9 prefetches.
        assert telemetry["leaf_passes"] >= 3, telemetry
        assert telemetry["leaf_passes"] + telemetry["prefetch_wasted"] <= 12
    finally:
        release.set()
        instance.shutdown()


# -- Neon R1 #9: max_passes <= parallelism still leaves a rescue slot -------------------


def test_parallelism_clamped_below_max_passes_keeps_rescue_slot(tmp_path):
    gate = threading.Event()

    def run_request(request, deadline=None, stop_check=None):
        if _first_label(request) == "fact-0" and request["message_count"] > 1:
            gate.wait(0.3)
            raise TimeoutError("provider read timed out")
        time.sleep(0.05)
        return _first_word_summary(request)

    instance = _engine(
        tmp_path, "m_le_p", threshold_full_sweep_parallelism=6,
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=6,
    )
    instance._config.leaf_chunk_tokens = count_message_tokens(_sweep_messages(1)[1]) * 2
    instance._run_leaf_summary_request = run_request
    try:
        instance.compress(_sweep_messages(40), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["parallelism"] == 5
        assert telemetry["leaf_passes"] >= 1, telemetry
        assert _leaf_nodes(instance)[0].summary == "summary of fact-0"
        assert telemetry["leaf_passes"] + telemetry["prefetch_wasted"] <= 6
    finally:
        instance.shutdown()


# -- Neon R1 #5: idle growth guard holds without a host token count --------------------


@pytest.mark.parametrize("observed", [None, 0])
def test_idle_fire_without_token_count_still_respects_growth_guard(tmp_path, monkeypatch, observed):
    instance = _idle_engine(
        tmp_path, f"idle_none_{observed}", leaf_chunk_tokens=40, dynamic_leaf_chunk_max=40,
        dynamic_leaf_chunk_enabled=True,
    )
    calls = []
    monkeypatch.setattr(
        engine_module, "summarize_with_escalation",
        lambda **kw: calls.append(kw) or ("idle summary", 1),
    )
    try:
        out = instance.compress(_idle_messages(30), current_tokens=20_000, trigger="idle")
        assert instance.get_status()["last_compression_status"] == "compacted"
        first_calls = len(calls)
        again = instance.compress(out, current_tokens=observed, trigger="idle")
        assert len(calls) == first_calls
        assert instance.get_status()["last_compression_status"] in {"noop", "sanitized"}
        assert instance.get_status()["last_compression_noop_reason"] in {
            "", "idle compaction: no new content since the last compaction",
        }
        assert len(again) == len(out)
    finally:
        instance.shutdown()


# -- Neon R1 #6: session reset / same-conversation /new clears the idle baseline --------


def test_session_reset_clears_idle_growth_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_module, "summarize_with_escalation", lambda **kw: ("s", 1))
    instance = _idle_engine(tmp_path, "idle_reset")
    try:
        instance.compress(_idle_messages(12), current_tokens=20_000, trigger="idle")
        assert instance.last_compression_rough_tokens > 0
        conversation_id = instance._conversation_id
        key = f"last_compression_rough_tokens:{conversation_id}"

        instance.on_session_reset()
        assert instance.last_compression_rough_tokens == 0
        assert instance._store.read_metadata_json(key) in (0, None)

        # /new keeping the conversation id (Telegram DM rotate_session).
        instance.on_session_start(
            "idle-session-2", platform="cli", context_length=200_000,
            conversation_id=conversation_id,
        )
        assert instance._conversation_id == conversation_id
        assert instance.last_compression_rough_tokens == 0
    finally:
        instance.shutdown()


def test_reset_session_counters_clears_idle_baseline(tmp_path):
    instance = _idle_engine(tmp_path, "idle_counters")
    try:
        instance.last_compression_rough_tokens = 90_000
        instance._reset_session_counters()
        assert instance.last_compression_rough_tokens == 0
    finally:
        instance.shutdown()


# -- Neon R1 #7: non-image media in _anthropic_content_blocks is priced ----------------


def test_anthropic_block_document_is_priced_with_text_content():
    import base64

    data = base64.b64encode(b"%PDF" + b"x" * 30_000).decode()
    document = {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": data},
    }
    msg = {"role": "user", "content": "please read", "_anthropic_content_blocks": [document]}
    plain = {"role": "user", "content": "please read"}
    assert count_message_tokens(msg) > count_message_tokens(plain) + 30_000 // 4


# -- Neon R1 #8: remaining non-finite float paths ---------------------------------------


@pytest.fixture
def isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    for spec in ENV_FIELD_SPECS:
        monkeypatch.delenv(spec.env_key, raising=False)
    monkeypatch.delenv("LCM_EMPTY_LIFECYCLE_GC_MAX_AGE_HOURS", raising=False)
    home = tmp_path / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    return home


class _Ctx:
    def __init__(self, settings):
        self._settings = settings

    def get_config(self, key, default=None):
        return self._settings.get(key, default)


@pytest.mark.parametrize("bad", ["inf", "nan", "-inf", "1e999"])
def test_non_finite_yaml_context_threshold_rejected(isolated_home, bad):
    (isolated_home / "config.yaml").write_text(f"context:\n  lcm:\n    context_threshold: {bad}\n")
    config = LCMConfig.from_env()
    assert config.context_threshold == LCMConfig().context_threshold


@pytest.mark.parametrize("bad", ["inf", "nan"])
def test_non_finite_yaml_compression_threshold_rejected(isolated_home, bad):
    (isolated_home / "config.yaml").write_text(f"compression:\n  enabled: true\n  threshold: {bad}\n")
    config = LCMConfig.from_env()
    assert config.context_threshold == LCMConfig().context_threshold


@pytest.mark.parametrize("bad", ["inf", "nan", "1e999"])
def test_non_finite_yaml_gc_max_age_rejected(isolated_home, bad):
    (isolated_home / "config.yaml").write_text(
        f"context:\n  lcm:\n    empty_lifecycle_gc_max_age_hours: {bad}\n"
    )
    config = LCMConfig.from_env()
    assert config.empty_lifecycle_gc_max_age_hours == LCMConfig().empty_lifecycle_gc_max_age_hours


@pytest.mark.parametrize("bad", ["inf", "nan", "lots"])
def test_bad_env_gc_max_age_does_not_hide_plugin_setting(isolated_home, monkeypatch, bad):
    monkeypatch.setenv("LCM_EMPTY_LIFECYCLE_GC_MAX_AGE_HOURS", bad)
    config = LCMConfig.from_plugin_context(_Ctx({"empty_lifecycle_gc_max_age_hours": 6}))
    assert config.empty_lifecycle_gc_max_age_hours == 6.0
    assert any("EMPTY_LIFECYCLE_GC_MAX_AGE_HOURS" in w for w in config.config_source_warnings)


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), "inf"])
def test_non_finite_plugin_gc_max_age_rejected(isolated_home, bad):
    config = LCMConfig.from_plugin_context(_Ctx({"empty_lifecycle_gc_max_age_hours": bad}))
    assert config.empty_lifecycle_gc_max_age_hours == LCMConfig().empty_lifecycle_gc_max_age_hours


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), float("-inf")])
def test_sweep_setting_rejects_non_finite_floats(bad):
    config = LCMConfig(threshold_full_sweep_max_seconds=bad)
    assert compaction_module._sweep_setting(
        config, "threshold_full_sweep_max_seconds", 120.0, float
    ) == 120.0


def test_programmatic_infinite_sweep_seconds_keeps_a_deadline(tmp_path, monkeypatch):
    clock = {"now": 1_000.0}
    monkeypatch.setattr(compaction_module.time, "monotonic", lambda: clock["now"])
    instance = _engine(
        tmp_path, "inf_seconds", threshold_full_sweep_max_seconds=float("inf"),
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=40,
    )
    deadlines = []

    def summary(request, deadline=None, stop_check=None):
        deadlines.append(deadline)
        return _first_word_summary(request)

    monkeypatch.setattr(instance, "_run_leaf_summary_request", summary)
    try:
        instance.compress(_sweep_messages(4), current_tokens=10_000)
        assert deadlines and all(d == 1_120.0 for d in deadlines)
    finally:
        instance.shutdown()


# -- Neon R1 #10: spend guard per conversation, breaker process-wide --------------------


def test_spend_guard_is_per_conversation_and_breaker_is_shared(tmp_path):
    from hermes_lcm.engine import LCMEngine

    engine = LCMEngine(config=LCMConfig(
        database_path=str(tmp_path / "pool.db"), summary_spend_max_calls=3,
    ))
    busy = engine.clone_for_agent()
    quiet = engine.clone_for_agent()
    same = engine.clone_for_agent()
    try:
        busy.on_session_start("busy-s", platform="cli", conversation_id="busy-chat")
        quiet.on_session_start("quiet-s", platform="cli", conversation_id="quiet-chat")
        same.on_session_start("busy-s2", platform="cli", conversation_id="busy-chat")
        guard = busy._summary_spend_guard
        assert all(guard.try_record_call(now=float(i)) for i in range(3))
        assert not busy._summary_spend_guard.allows(now=3.0)
        # Another conversation in the same gateway keeps its LLM summaries.
        assert quiet._summary_spend_guard.allows(now=3.0)
        # A second agent on the same conversation shares that conversation's budget.
        assert same._summary_spend_guard is guard
        # Route health stays process-wide.
        busy._summary_circuit_breaker.record_failure("m")
        busy._summary_circuit_breaker.record_failure("m")
        assert not quiet._summary_circuit_breaker.allows("m")
    finally:
        for instance in (busy, quiet, same, engine):
            instance.shutdown()


def test_spend_guard_pool_is_bounded():
    from hermes_lcm.escalation import SummarySpendGuardPool

    pool = SummarySpendGuardPool(max_calls=2, window_seconds=60, backoff_seconds=60, max_entries=3)
    first = pool.guard_for("a")
    for key in ("b", "c", "d"):
        pool.guard_for(key)
    assert len(pool) == 3
    assert pool.guard_for("a") is not first  # evicted, fresh window


# -- Neon R1 #11 -----------------------------------------------------------------------


def test_explicit_trigger_consumes_host_seed(tmp_path):
    instance = _idle_engine(tmp_path, "seed_consumed")
    try:
        instance._compression_telemetry_seed = {"attempt_id": "a1", "trigger_source": "idle"}
        assert instance._resolve_compress_trigger("manual") == "manual"
        # The leftover seed must not turn a later plain compaction into an idle one.
        assert instance._resolve_compress_trigger(None) == ""
    finally:
        instance.shutdown()


def test_dropped_covered_prefix_counts_its_summary_tokens(tmp_path):
    """After an abort, the published leaves replace the dropped rows in the estimate."""
    instance = _engine(
        tmp_path, "covered_tokens", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=40,
    )
    big = " pad" * 400
    calls = {"n": 0}

    def run_request(request, deadline=None, stop_check=None):
        calls["n"] += 1
        if calls["n"] == 3:
            raise _HostAbort()
        summary, level = _first_word_summary(request)
        return (summary + big if calls["n"] <= 2 else summary), level

    instance._run_leaf_summary_request = run_request
    messages = _sweep_messages(8)
    try:
        with pytest.raises(_HostAbort):
            instance.compress(messages, current_tokens=None)
        published = sum(n.token_count for n in _leaf_nodes(instance))
        assert published > 600
        total = count_messages_tokens(messages)
        dropped = count_messages_tokens(messages[1:3])
        per_pass = count_message_tokens(messages[3]) - count_tokens("summary of fact-2")
        # Ignoring the published summaries, two more passes would reach this target.
        instance._config.threshold_full_sweep_target_tokens = total - dropped - 2 * per_pass + 1
        instance.compress(messages, current_tokens=None)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["stop_reason"] != "active_target_reached", telemetry
        assert telemetry["leaf_passes"] > 2
    finally:
        instance.shutdown()


# -- Sol Medium #6: repair never clears the degraded flag from a partial source ---------


def test_degraded_repair_skips_leaf_with_missing_source_rows(tmp_path, monkeypatch):
    instance = LCMEngineForRepair(tmp_path)
    try:
        monkeypatch.setattr(engine_module, "summarize_with_escalation", lambda **kw: ("TRUNC", 3))
        instance.compress(_repair_messages(), force=True)
        node = instance._dag.get_session_nodes("deg-session")[0]
        assert instance._dag.is_node_degraded(node.node_id)
        assert len(node.source_ids) >= 2
        calls = []
        monkeypatch.setattr(
            engine_module, "summarize_with_escalation",
            lambda **kw: calls.append(kw) or ("repaired from a subset", 1),
        )
        real_get_batch = instance._store.get_batch
        missing = node.source_ids[-1]

        def partial_get_batch(ids):
            rows = real_get_batch(ids)
            rows.pop(missing, None)
            return rows

        monkeypatch.setattr(instance._store, "get_batch", partial_get_batch)
        assert instance._maybe_repair_degraded_summary() is False
        assert calls == []
        assert instance._dag.is_node_degraded(node.node_id)
        assert instance._dag.get_node(node.node_id).summary == "TRUNC"
    finally:
        instance.shutdown()


def test_degraded_repair_skips_condensed_node_with_missing_child(tmp_path, monkeypatch):
    instance = LCMEngineForRepair(tmp_path)
    try:
        node = type("N", (), {})()
        node.source_type = "nodes"
        node.source_ids = [101, 102]
        child = type("C", (), {"node_id": 101, "summary": "child", "token_count": 5})()
        monkeypatch.setattr(instance._dag, "get_source_nodes", lambda n: [child])
        assert instance._degraded_summary_source_text(node) == ("", 0)
    finally:
        instance.shutdown()


def LCMEngineForRepair(tmp_path):
    from hermes_lcm.engine import LCMEngine

    engine = LCMEngine(config=LCMConfig(
        database_path=str(tmp_path / "repair.db"), fresh_tail_count=1, leaf_chunk_tokens=10,
    ))
    engine.on_session_start("deg-session", platform="cli", context_length=200_000)
    return engine


def _repair_messages():
    return [
        {"role": "user", "content": "old question " + "q" * 400},
        {"role": "assistant", "content": "old answer " + "a" * 400},
        {"role": "user", "content": "fresh"},
    ]


def test_metadata_reset_value_is_json_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_module, "summarize_with_escalation", lambda **kw: ("s", 1))
    instance = _idle_engine(tmp_path, "idle_json")
    try:
        instance.compress(_idle_messages(12), current_tokens=20_000, trigger="idle")
        key = f"last_compression_rough_tokens:{instance._conversation_id}"
        instance._forget_last_compression_rough_tokens()
        assert json.dumps(instance._store.read_metadata_json(key)) == "0"
    finally:
        instance.shutdown()
