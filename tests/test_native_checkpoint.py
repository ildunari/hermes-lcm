"""Hermes hands off a provider checkpoint before it gets the next usage sample."""

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.oversized_turn import OversizedTurnError

ROUTE = dict(
    model="gpt-6.3-astra",
    context_length=272000,
    provider="openai-codex",
    api_mode="codex_responses",
    base_url="https://chatgpt.com/backend-api/codex",
)


@pytest.fixture
def engine(tmp_path):
    instance = LCMEngine(
        config=LCMConfig(
            database_path=str(tmp_path / "lcm.db"),
            large_output_externalization_path=str(tmp_path / "externalized"),
            context_threshold=0.8,
            fresh_tail_count=16,
            fresh_tail_max_tokens=50000,
        ),
        hermes_home=str(tmp_path),
    )
    instance.update_model(**ROUTE)
    instance.on_session_start("test-checkpoint", platform="cli")
    try:
        yield instance
    finally:
        instance.shutdown()


@pytest.mark.parametrize("usage", [{"prompt_tokens": 12450}, {}, None])
def test_checkpoint_invalidates_rough_pressure_for_one_response(engine, usage):
    engine.update_from_response({"prompt_tokens": 217802, "completion_tokens": 1024})
    engine.last_compression_rough_tokens = 230000
    engine.note_native_compaction_checkpoint()
    assert engine.awaiting_real_usage_after_compression
    assert engine.last_real_prompt_tokens == 217802
    assert engine.last_prompt_tokens == 217802  # still displayed for the completed turn
    assert engine.last_completion_tokens == 1024
    assert not engine.should_compress()
    assert engine.last_compression_rough_tokens == 0
    # The local estimate includes ciphertext and the replaced prefix.
    assert engine.should_defer_preflight_to_real_usage(1300000)
    assert not engine.should_defer_preflight_to_real_usage(1234)
    assert engine.should_compress(300000)  # explicit overflow recovery remains available
    if usage is None:
        engine.note_usage_less_response()
    else:
        engine.update_from_response(usage)
    assert not engine.awaiting_real_usage_after_compression
    assert not engine.should_defer_preflight_to_real_usage(1300000)
    assert engine.last_prompt_tokens == (12450 if usage else 0)
    assert engine.last_real_prompt_tokens == engine.last_prompt_tokens


def test_checkpoint_is_scoped_to_session_and_route(engine):
    engine.update_from_response({"prompt_tokens": 217802})
    engine.note_native_compaction_checkpoint()
    clone = engine.clone_for_agent()
    try:
        assert not clone.awaiting_real_usage_after_compression
    finally:
        clone.shutdown()
    engine.update_model(**ROUTE)
    assert engine.awaiting_real_usage_after_compression
    engine.update_model(**{**ROUTE, "provider": "other"})
    assert not engine.awaiting_real_usage_after_compression
    assert engine.last_real_prompt_tokens == engine.last_prompt_tokens == 0
    engine.update_model(**ROUTE)
    engine.note_native_compaction_checkpoint()
    engine.on_session_start("other-session", platform="cli")
    assert not engine.awaiting_real_usage_after_compression


def test_rebinding_does_not_restore_old_idle_baseline(engine):
    engine._remember_last_compression_rough_tokens(240000)
    engine.note_native_compaction_checkpoint()
    engine.update_from_response({"prompt_tokens": 1234})
    engine.on_session_start("test-checkpoint", platform="cli")
    assert engine.last_compression_rough_tokens == 0


def _history():
    return [
        {"role": "user", "content": "prefix"},
        {
            "role": "assistant",
            "content": "done",
            "codex_reasoning_items": [{"type": "compaction", "encrypted_content": "opaque"}],
        },
        {"role": "user", "content": "next"},
    ]


@pytest.mark.parametrize("state", ["unverified", "pending", "answered"])
def test_subthreshold_host_estimate_wins_only_after_verified_checkpoint(engine, state):
    engine.update_model(**{**ROUTE, "context_length": 40000})
    messages = _history()
    messages[:0] = [
        {"role": "user", "content": str(i) + " old" * 4000} for i in range(64)
    ]
    if state != "unverified":
        engine.note_native_compaction_checkpoint()
    if state == "answered":
        engine.update_from_response({"prompt_tokens": 1000})
    assert not engine.should_compress(1100)
    assert engine.should_compress_preflight(messages) is (state == "unverified")
    assert engine._store.get_session_count("test-checkpoint") == len(messages)
    assert engine.should_compress(60000)


@pytest.mark.parametrize("child", [False, True], ids=["foreground", "stateless-child"])
@pytest.mark.parametrize("keep", [False, True], ids=["rewind", "retain"])
def test_checkpoint_pressure_follows_the_retained_history(engine, child, keep):
    if child:
        engine.update_from_response({"prompt_tokens": 1200})
        engine._mark_thread_context_stateless("auxiliary:session")
    try:
        engine.update_from_response({"prompt_tokens": 250000})
        assert engine.should_compress()
        engine.note_native_compaction_checkpoint()
        engine.begin_turn_request(_history() if keep else _history()[:1])
        assert engine.should_defer_preflight_to_real_usage(300000) is keep
        assert engine.last_real_prompt_tokens == (250000 if keep else 0)
        assert not engine.should_compress()
    finally:
        if child:
            engine._unmark_thread_context_auxiliary_session("auxiliary:session")
    if child:
        assert engine.last_real_prompt_tokens == 1200
        assert not engine.should_compress()


@pytest.mark.parametrize("child", [False, True], ids=["ignored", "stateless-child"])
@pytest.mark.parametrize("keep", [False, True], ids=["evicted", "retained"])
def test_fallback_deferral_follows_returned_carrier(engine, monkeypatch, child, keep):
    monkeypatch.setattr(engine, "_get_host_fallback_compressor", lambda: None)
    if child:
        engine.note_native_compaction_checkpoint()
        engine._mark_thread_context_stateless("auxiliary:session")
    else:
        engine._session_ignored = True
    try:
        engine.note_native_compaction_checkpoint()
        engine.update_from_response({"prompt_tokens": 3000})
        turns = [{"role": ("user", "assistant")[i % 2], "content": f"turn {i}"} for i in range(80)]
        turns[79 if keep else 39] = _history()[1]
        result = engine.compress(turns, current_tokens=600000, force=True)
        assert 0 < len(result) < len(turns)
        assert any(m.get("codex_reasoning_items") for m in result) is keep
        engine.awaiting_real_usage_after_compression = True  # host's local-compaction callback
        assert engine.should_defer_preflight_to_real_usage(300000) is keep
        if child and keep:
            engine.begin_turn_request([turns[0]])
            assert not engine.should_defer_preflight_to_real_usage(300000)
    finally:
        if child:
            engine._clear_thread_context_stateless("auxiliary:session")
    assert engine._store.get_session_count("test-checkpoint") == 0
    if child:
        assert engine.should_defer_preflight_to_real_usage(300000)


def test_local_overflow_eviction_cannot_rearm_native_deferral(engine):
    engine._config.max_assembly_tokens = 200
    carrier = dict(_history()[1], content="old answer " * 500)
    messages = [{"role": "system", "content": "rules"}, carrier, _history()[-1]]
    engine.note_native_compaction_checkpoint()
    engine.update_from_response({"prompt_tokens": 100})
    result = engine.compress(messages, current_tokens=1200)
    assert result == [messages[0], messages[-1]]
    assert engine.compression_count == 0  # assembly-only recovery, not a new summary
    engine.awaiting_real_usage_after_compression = True
    assert not engine.should_defer_preflight_to_real_usage(300000)


def test_stateless_checkpoint_cannot_arm_parent(engine):
    engine.update_from_response({"prompt_tokens": 999})
    engine._mark_thread_context_stateless("auxiliary:session")
    try:
        engine.note_native_compaction_checkpoint()
        assert engine.should_defer_preflight_to_real_usage(300000)
        engine.update_from_response({"prompt_tokens": 100})
        assert not engine.awaiting_real_usage_after_compression
        assert engine.last_real_prompt_tokens == 100
    finally:
        engine._clear_thread_context_stateless("auxiliary:session")
    assert not engine.awaiting_real_usage_after_compression
    assert engine.last_real_prompt_tokens == 999


def test_reused_child_id_cannot_inherit_checkpoint_or_usage(engine):
    sid = "auxiliary:session"
    engine._mark_thread_context_stateless(sid)
    engine.update_from_response({"prompt_tokens": 5000})
    engine.note_native_compaction_checkpoint()
    assert engine.awaiting_real_usage_after_compression
    engine._unmark_thread_context_auxiliary_session(sid)
    engine._mark_thread_context_stateless(sid)
    try:
        assert not engine.awaiting_real_usage_after_compression
        assert engine.last_real_prompt_tokens == 0
    finally:
        engine._unmark_thread_context_auxiliary_session(sid)


@pytest.mark.parametrize("boundary", ["new-turn", "usage-less", "compress"])
def test_child_estimate_expires_without_spending_parent_estimate(engine, monkeypatch, boundary):
    engine.update_model(**{**ROUTE, "context_length": 40000})
    monkeypatch.setattr(engine, "_get_host_fallback_compressor", lambda: None)
    messages = _history()
    messages[0]["content"] = "old history " * 60000
    engine.note_native_compaction_checkpoint()
    assert not engine.should_compress(950)
    engine._mark_thread_context_stateless("auxiliary:session")
    try:
        assert not engine.awaiting_real_usage_after_compression
        engine.note_native_compaction_checkpoint()
        assert not engine.should_compress(1000)
        assert not engine.should_compress_preflight(messages)
        engine.update_from_response({"prompt_tokens": 1000})
        assert not engine.awaiting_real_usage_after_compression
        assert not engine.should_compress(1100)
        if boundary == "new-turn":
            engine.begin_turn_request(messages)
        elif boundary == "usage-less":
            engine.note_usage_less_response()
        else:
            turns = [{"role": ("user", "assistant")[i % 2], "content": str(i)} for i in range(80)] + _history()
            result = engine.compress(turns, current_tokens=100000, force=True)
            assert len(result) < len(turns) and _history()[1] in result
        assert engine.should_compress_preflight(messages)
        assert engine.last_real_prompt_tokens == 1000
        assert not engine.should_compress(1050)
        assert not engine.should_compress_preflight(messages)  # same checkpoint, fresh estimate
    finally:
        engine._clear_thread_context_stateless("auxiliary:session")
    assert engine._store.get_session_count("test-checkpoint") == 0
    assert engine.should_defer_preflight_to_real_usage(300000)
    assert not engine.should_compress_preflight(messages)


def test_checkpoint_cannot_hide_impossible_new_user_input(engine):
    engine.update_model(**{**ROUTE, "context_length": 40000})
    messages = _history()
    messages[-1]["content"] = "line of log text\n" * 15000
    engine.note_native_compaction_checkpoint()
    engine.begin_turn_request(messages)
    assert not engine.should_defer_preflight_to_real_usage(60000)
    assert engine.should_compress(60000)
    with pytest.raises(OversizedTurnError):
        engine.compress(messages, current_tokens=60000)
    assert engine.compression_count == 0


@pytest.mark.parametrize("payload", ["opaque", "   ", 123])
def test_sanitize_empty_checkpoint_carrier(engine, payload):
    carrier = _history()[1]
    carrier["content"] = ""
    carrier["codex_reasoning_items"][0]["encrypted_content"] = payload
    cleaned = engine._sanitize_active_context_messages([carrier], insert_missing_tool_stubs=False)
    assert cleaned == ([carrier] if payload == "opaque" else [])


@pytest.mark.parametrize("bypass", ["_session_ignored", "_session_stateless"])
def test_checkpoint_with_bypass_does_not_write_or_trim(engine, monkeypatch, bypass):
    engine.update_model(**{**ROUTE, "context_length": 40000})
    setattr(engine, bypass, True)
    messages = _history()
    messages[0]["content"] = "old history " * 60000
    writes = []
    monkeypatch.setattr(engine._store, "write_metadata_json", lambda *a, **kw: writes.append(a))
    engine.note_native_compaction_checkpoint()
    assert not writes
    assert engine.awaiting_real_usage_after_compression is True
    assert not engine.should_compress(1200)
    assert not engine.should_compress_preflight(messages)
    assert engine._store.get_session_count("test-checkpoint") == 0
    assert engine.should_compress(60000)


@pytest.mark.parametrize("target", ["test-checkpoint", "rotated-thread"])
def test_deferred_boundary_notification_preserves_host_wait(engine, target):
    engine.last_prompt_tokens = -1
    engine.awaiting_real_usage_after_compression = True
    engine.on_session_start(target, old_session_id="test-checkpoint", boundary_reason="compression", platform="cli")
    assert engine.awaiting_real_usage_after_compression is True
    engine.update_from_response({})
    assert not engine.awaiting_real_usage_after_compression


def test_effective_context_echo_keeps_checkpoint(engine):
    route = {**ROUTE, "model": "gpt-5.4", "context_length": 400000}
    engine.update_model(**route)
    engine.on_session_start("test-checkpoint", platform="cli")
    assert engine.context_length == 272000
    engine.note_native_compaction_checkpoint()
    engine.on_session_start("test-checkpoint", platform="cli", context_length=engine.context_length)
    assert engine.should_defer_preflight_to_real_usage(300000)
    engine.update_model(**{**route, "context_length": engine.context_length})
    assert engine.should_defer_preflight_to_real_usage(300000)
    engine.update_model(**{**route, "context_length": 64000})
    assert not engine.should_defer_preflight_to_real_usage(300000)


def test_partial_local_pass_still_allows_overflow_preflight(engine):
    engine.update_model(model="local", provider="local", context_length=128000)
    engine.last_prompt_tokens = -1
    engine.awaiting_real_usage_after_compression = True
    assert not engine.should_defer_preflight_to_real_usage(135000)
    assert engine.should_compress(135000)
    engine.update_from_response({"prompt_tokens": 20000})
    assert not engine.awaiting_real_usage_after_compression


def test_native_preflight_cache_hit_only_applies_replay_cleanup(engine, monkeypatch):
    from hermes_lcm import escalation

    engine.update_model(**{**ROUTE, "context_length": 40000})
    monkeypatch.setattr(engine._config, "large_output_externalization_enabled", True)
    monkeypatch.setattr(engine._config, "large_output_active_replay_stubbing_enabled", True)
    monkeypatch.setattr(engine._config, "large_output_active_replay_stub_threshold_tokens", 1500)
    summaries = []
    monkeypatch.setattr(escalation, "_call_llm_for_summary", lambda *a, **kw: summaries.append(1) or "stub")
    messages: list[dict] = [{"role": "user", "content": str(i) + " old" * 1700} for i in range(64)]
    messages.extend([
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "a", "content": "large result " * 7000},
        *_history(),
    ])
    cached = list(messages)
    cached[-2] = dict(messages[-2], codex_reasoning_items=[{"type": "compaction", "encrypted_content": "old"}])
    engine.ingest(cached)
    engine.note_native_compaction_checkpoint()
    engine.begin_turn_request(messages)
    assert not engine.should_compress(1000)
    assert engine.should_compress_preflight(messages)
    cleaned = engine.compress(messages, current_tokens=1000, trigger="engine_preflight")
    assert not summaries and not engine.compression_count
    assert len(cleaned) == len(messages)
    assert cleaned[65]["content"].startswith("[Externalized")
    assert cleaned[-2] == messages[-2]


@pytest.mark.parametrize("capture", ["inside", "before", "setter", "direct", "retired", "reused"])
def test_first_child_frame_owns_the_live_checkpoint(engine, tmp_path, capture):
    from .test_lcm_engine import TestSessionRollover

    class Child(TestSessionRollover.HostAgentFrame):
        def arm(self):
            if capture == "setter":
                engine.awaiting_real_usage_after_compression = True
                assert not engine.should_defer_preflight_to_real_usage(300000)
                return engine.awaiting_real_usage_after_compression
            else:
                engine.note_native_compaction_checkpoint()
            return engine.should_defer_preflight_to_real_usage(300000)

        def preflight(self, messages):
            assert not engine.should_compress(1000)
            return engine.should_compress_preflight(messages)

        def unpriced(self):
            engine.note_usage_less_response()
            assert not engine.awaiting_real_usage_after_compression

        def waiting(self):
            return engine.should_defer_preflight_to_real_usage(300000)

    def prior_handoff():
        engine.on_session_start("continuation", boundary_reason="compression", old_session_id="prior", platform="telegram")

    child = Child("continuation", "child", tmp_path)
    if capture == "retired":
        old = Child("continuation", "test-checkpoint", tmp_path)
        old.on_session_start(engine)
        old.on_session_end(engine, [])
        engine._mark_thread_context_stateless(child.session_id)
        assert not old.arm()
    elif capture in {"direct", "before"}:
        engine._mark_thread_context_stateless(child.session_id)
    else:
        if capture == "reused":
            engine._mark_thread_context_stateless("prior")
            prior_handoff()
        parent = Child("child", "test-checkpoint", tmp_path)
        parent.on_session_start(engine)
        parent.on_compression_boundary(engine, child.session_id)
        if capture == "reused":
            assert not Child(child.session_id, "prior", tmp_path).arm()

    assert child.thread_context_session_id(engine) == child.session_id
    if capture == "before":
        assert engine._thread_context_session_id() == child.session_id
        engine.note_native_compaction_checkpoint()
        assert engine.awaiting_real_usage_after_compression
        child.unpriced()
        assert not Child(child.session_id, "child", tmp_path).arm()
    else:
        assert child.arm()
    if capture == "reused":
        prior_handoff()
        assert child.waiting()
    child.update_from_response(engine, {"prompt_tokens": 1000})
    messages = _history()
    messages[0]["content"] = "old " * 400000
    # An ordinary wait ends here. A retained native carrier still prices
    # the request using the host estimate rather than the unpruned log.
    assert child.preflight(messages) is (capture == "setter")
