"""Optional offline integration tests with the installed Hermes host, no provider I/O."""

import json
from types import SimpleNamespace

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

pytest.importorskip("agent.turn_context", exc_type=ModuleNotFoundError)
from agent.chat_completion_helpers import build_assistant_message
from agent.codex_runtime import _record_codex_app_server_compaction, _record_codex_app_server_usage
from agent.turn_context import _hydrate_from_history
from agent.turn_context_compaction import CompactionOutcome, _preflight_compression, idle_compaction_admission
from agent.turn_preflight import compress_after_tool_results
from agent.usage_anchor import capture_usage_anchor, set_usage_anchor


def _agent(tmp_path, *, sweep=False):
    engine = LCMEngine(
        config=LCMConfig(
            database_path=str(tmp_path / "messages.db"),
            large_output_externalization_path=str(tmp_path / "payloads"),
            threshold_full_sweep_enabled=sweep,
            fresh_tail_max_tokens=25000 if sweep else 50000,
            context_threshold=0.8 if sweep else 0.85,
        ),
        hermes_home=str(tmp_path),
    )
    engine.update_model(model="gpt-6.3-astra", context_length=272000,
                        provider="openai-codex", api_mode="codex_responses",
                        base_url="https://chatgpt.com/backend-api/codex")
    engine.on_session_start("test-checkpoint", platform="cli")
    return SimpleNamespace(
        context_compressor=engine, model=engine.model, provider=engine.provider,
        api_mode=engine.api_mode, base_url=engine.base_url, _base_url_lower=engine.base_url,
        _base_url_hostname="chatgpt.com", runtime_capabilities={"native_compaction": True},
        codex_responses_native_compaction="auto", compression_enabled=True,
        compression_idle_compact_after_seconds=0 if sweep else 14400, tools=[],
        _extract_reasoning=lambda m: None, _strip_think_blocks=lambda s: s,
        _todo_store=SimpleNamespace(has_items=lambda: True), _user_turn_count=0,
        _memory_nudge_interval=0, session_id="test-checkpoint", _session_db=None,
    )


def _checkpoint(issuer="codex_backend"):
    return SimpleNamespace(content="ok", codex_reasoning_items=[{
        "type": "compaction", "encrypted_content": "opaque-checkpoint", "_issuer_kind": issuer,
    }])


@pytest.mark.parametrize("sweep", [False, True])
def test_capture_and_cold_restore_with_real_host(tmp_path, sweep):
    history = [{"role": "user", "content": "prechecktoken"}]
    agent = _agent(tmp_path, sweep=sweep)
    engine = agent.context_compressor
    try:
        engine.ingest(history)
        engine.update_from_response({"prompt_tokens": 250000})
        set_usage_anchor(agent, capture_usage_anchor(250000, 100, history), turn_base=True)
        assert agent._usage_anchor is not None
        msg = build_assistant_message(agent, _checkpoint(), "stop")
        assert agent._usage_anchor is None
        assert engine.awaiting_real_usage_after_compression
        history.append(msg)
        engine.ingest(history)
        assert idle_compaction_admission(agent, history, "", 15000) is None
        result = compress_after_tool_results(
            agent, messages=history, system_message=None, user_message="prechecktoken",
            active_system_prompt="", conversation_history=history, compression_attempts=0,
            max_compression_attempts=3, effective_task_id="t", final_response=None,
            turn_exit_reason=None, current_turn_user_idx=0,
        )
        assert result.compression_attempts == 0 and result.messages is history
    finally:
        engine.shutdown()
    agent = _agent(tmp_path, sweep=sweep)
    engine = agent.context_compressor
    try:
        assert not engine.awaiting_real_usage_after_compression
        _hydrate_from_history(agent, history)
        assert engine.awaiting_real_usage_after_compression
        history.append({"role": "user", "content": "postchecktoken"})
        engine.begin_turn_request(history)
        assert engine.should_defer_preflight_to_real_usage(1300000)
        engine.ingest(history)
        engine.update_from_response({"prompt_tokens": 1000})
        assert not engine.awaiting_real_usage_after_compression
        for token in ("prechecktoken", "postchecktoken"):
            found = json.loads(engine.handle_tool_call("lcm_grep", {"query": token}))
            assert len(found["results"]) == 1
            row = found["results"][0]
            expanded = engine.handle_tool_call("lcm_expand", {"store_id": row["store_id"]})
            assert token in expanded
        assert engine._store.get_session_count("test-checkpoint") == len(history)
        assert engine.compression_count == 0
    finally:
        engine.shutdown()


@pytest.mark.parametrize("disabled", [False, True])
def test_ineligible_checkpoint_does_not_defer(tmp_path, disabled):
    agent = _agent(tmp_path)
    try:
        if disabled:
            agent.codex_responses_native_compaction = False
        msg = build_assistant_message(agent, _checkpoint() if disabled else _checkpoint("openai_api"), "stop")
        _hydrate_from_history(agent, [msg])
        assert not agent.context_compressor.awaiting_real_usage_after_compression
    finally:
        agent.context_compressor.shutdown()


def test_real_turn_start_defers_large_ciphertext_then_respects_new_anchor(tmp_path):
    agent = _agent(tmp_path)
    engine = agent.context_compressor
    try:
        checkpoint = _checkpoint()
        checkpoint.codex_reasoning_items[0]["encrypted_content"] = "ABCdfh069z" * 210000
        messages = [{"role": "user", "content": str(i) + " old" * 4000} for i in range(70)]
        messages.append(build_assistant_message(agent, checkpoint, "stop"))
        messages.append({"role": "user", "content": "next"})
        engine.begin_turn_request(messages)
        out = CompactionOutcome(messages, "", messages[:-1], len(messages) - 1)
        _preflight_compression(agent, out, None, "next", "test")
        assert engine.awaiting_real_usage_after_compression and not out.compressed
        engine.update_from_response({"prompt_tokens": 1100})
        set_usage_anchor(agent, capture_usage_anchor(1100, 50, messages), turn_base=True)
        _preflight_compression(agent, out, None, "next", "test")
        assert agent._request_pressure_anchored and not out.compressed
        # Rewriting the prompt invalidates the usage anchor. The host still
        # prices the pruned request rather than counting opaque ciphertext.
        set_usage_anchor(agent, None)
        _preflight_compression(agent, out, None, "next", "test")
        assert not agent._request_pressure_anchored and not out.compressed
        assert engine._store.get_session_count("test-checkpoint") == len(messages)
    finally:
        engine.shutdown()


def test_app_server_boundary_with_usage_less_reply_is_not_sticky(tmp_path):
    agent = _agent(tmp_path)
    engine = agent.context_compressor
    try:
        agent.api_mode = "codex_app_server"
        agent.session_api_calls = 0
        engine.update_model(model=agent.model, context_length=272000, provider=agent.provider, api_mode=agent.api_mode)
        assert _record_codex_app_server_compaction(agent, SimpleNamespace(), force=True)
        assert engine.awaiting_real_usage_after_compression
        assert _record_codex_app_server_usage(agent, SimpleNamespace()) == {}
        assert not engine.awaiting_real_usage_after_compression
        assert engine.should_compress(300000)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("sweep", [True, False])
def test_local_non_native_admission_and_compaction(tmp_path, monkeypatch, sweep):
    from hermes_lcm import escalation

    agent = _agent(tmp_path, sweep=sweep)
    engine = agent.context_compressor
    try:
        agent.provider, agent.model, agent.api_mode = "cli-proxy", "claude-opus-5-5", "chat_completions"
        agent.codex_responses_native_compaction = False
        engine.update_model(model=agent.model, context_length=100000, provider=agent.provider, api_mode=agent.api_mode)
        messages = [
            {"role": "assistant" if i % 2 else "user", "content": str(i) + " test" * 1300}
            for i in range(70)
        ] + [{"role": "user", "content": "keep this newest request"}]
        assert not engine.should_defer_preflight_to_real_usage(95000)
        assert engine.should_compress(95000)
        set_usage_anchor(agent, capture_usage_anchor(95000, 50, messages), turn_base=True)
        admitted = idle_compaction_admission(agent, messages, "", 15000)
        assert (admitted is None) is sweep
        monkeypatch.setattr(escalation, "_call_llm_for_summary", lambda *a, **kw: "A compact test summary.")
        result = engine.compress(messages, current_tokens=95000)
        assert engine.compression_count == 1
        assert len(result) < len(messages)
        assert result[-1]["content"] == "keep this newest request"
        assert engine._store.get_session_count("test-checkpoint") == len(messages)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("replacement", ["replace", "more"])
def test_real_host_rewind_releases_stale_pressure_floor(tmp_path, replacement):
    from agent.conversation_loop import _pressure_with_real_floor

    engine = _agent(tmp_path).context_compressor
    try:
        engine.update_model(model="local", provider="local", context_length=128000)
        history = [{"role": "user", "content": "start"}, {"role": "assistant", "content": "first"},
                   {"role": "user", "content": "more"}, {"role": "assistant", "content": "second"}]
        engine.ingest(history)
        engine.update_from_response({"prompt_tokens": 120000})
        engine.begin_turn_request(history + [{"role": "user", "content": "continue"}])
        assert _pressure_with_real_floor(engine, 5000) == 120000
        rewound = history[:2] + [{"role": "user", "content": replacement}]
        engine.begin_turn_request(rewound)
        assert _pressure_with_real_floor(engine, 5000) == 5000
        engine.ingest(rewound)
        rows = engine._store.get_session_messages("test-checkpoint", limit=10)
        assert [row["content"] for row in rows] == [msg["content"] for msg in history] + [replacement]
    finally:
        engine.shutdown()
