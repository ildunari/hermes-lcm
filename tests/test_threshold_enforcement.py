"""Regression tests: summary-producing leaf compaction honours threshold_tokens.

Live evidence showed ``should_compress_preflight`` requesting compress() at
~82k tokens against a 425k threshold whenever ingest produced a replay diff,
and compress() then running a leaf pass regardless of the threshold.
"""

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_messages_tokens


def _messages():
    return [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "old backlog " + "compressible backlog segment " * 60},
        {"role": "assistant", "content": "old answer " + "answer segment words " * 60},
        {"role": "user", "content": "fresh question a"},
        {"role": "assistant", "content": "fresh answer b"},
        {"role": "user", "content": "fresh question c"},
    ]


def _engine(tmp_path, **overrides):
    config = LCMConfig(
        database_path=str(tmp_path / "threshold.db"),
        fresh_tail_count=3,
        leaf_chunk_tokens=20,
        **overrides,
    )
    engine = LCMEngine(config=config)
    engine.on_session_start("threshold-session", platform="cli", context_length=1_000_000)
    return engine


def _with_replay_diff(engine, monkeypatch):
    """Make ingest return a replay view that differs without a cleanup marker."""
    original = engine._ingest_messages

    def ingest(messages):
        replay = original(messages)
        replay = [dict(msg) for msg in replay]
        replay[-1]["content"] = str(replay[-1]["content"]) + " (normalized)"
        return replay

    monkeypatch.setattr(engine, "_ingest_messages", ingest)


def _fake_summary(engine, monkeypatch, calls):
    def summarize(chunk, **_kwargs):
        calls.append(len(chunk))
        return list(chunk), 100, "Summary.\nExpand for details about: old", 1, 0

    monkeypatch.setattr(engine, "_summarize_leaf_chunk_with_rescue", summarize)


def test_replay_diff_preflight_does_not_request_leaf_compaction_below_threshold(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    try:
        messages = _messages()
        assert engine.threshold_tokens > count_messages_tokens(messages)
        eligible, _ = engine._leaf_compaction_candidate_status(messages)
        assert eligible, "fixture must have a leaf-eligible backlog"
        _with_replay_diff(engine, monkeypatch)
        assert engine.should_compress_preflight(messages) is False
    finally:
        engine.shutdown()


def test_replay_diff_preflight_still_requests_leaf_compaction_at_threshold(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    try:
        messages = _messages()
        engine.threshold_tokens = 50
        assert count_messages_tokens(messages) >= engine.threshold_tokens
        _with_replay_diff(engine, monkeypatch)
        assert engine.should_compress_preflight(messages) is True
    finally:
        engine.shutdown()


def test_replay_diff_preflight_legacy_behaviour_when_enforcement_disabled(tmp_path, monkeypatch):
    engine = _engine(tmp_path, enforce_compaction_threshold=False)
    try:
        messages = _messages()
        assert engine.threshold_tokens > count_messages_tokens(messages)
        _with_replay_diff(engine, monkeypatch)
        assert engine.should_compress_preflight(messages) is True
    finally:
        engine.shutdown()


def test_normal_compress_below_threshold_is_noop(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    calls: list[int] = []
    _fake_summary(engine, monkeypatch, calls)
    try:
        messages = _messages()
        tokens = count_messages_tokens(messages)
        assert tokens < engine.threshold_tokens
        result = engine.compress(messages, current_tokens=tokens)
        assert calls == []
        assert engine._dag.get_session_nodes("threshold-session") == []
        assert engine.last_compression_status == "noop"
        assert "below compaction threshold" in engine.last_compression_noop_reason
        assert len(result) == len(messages)
    finally:
        engine.shutdown()


def test_forced_compress_below_threshold_still_summarizes(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    calls: list[int] = []
    _fake_summary(engine, monkeypatch, calls)
    try:
        messages = _messages()
        engine.compress(messages, current_tokens=count_messages_tokens(messages), force=True)
        assert calls
        assert engine._dag.get_session_nodes("threshold-session")
    finally:
        engine.shutdown()


def test_normal_compress_at_threshold_summarizes(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    calls: list[int] = []
    _fake_summary(engine, monkeypatch, calls)
    try:
        messages = _messages()
        engine.threshold_tokens = 50
        engine.compress(messages, current_tokens=count_messages_tokens(messages))
        assert calls
        assert engine.last_compression_status == "compacted"
    finally:
        engine.shutdown()


def test_enforce_compaction_threshold_env_and_plugin_config(monkeypatch):
    monkeypatch.setenv("LCM_ENFORCE_COMPACTION_THRESHOLD", "false")
    assert LCMConfig.from_env().enforce_compaction_threshold is False
    monkeypatch.delenv("LCM_ENFORCE_COMPACTION_THRESHOLD")
    assert LCMConfig.from_env().enforce_compaction_threshold is True

    class _Ctx:
        def get_config(self, key, default):
            return {"enforce_compaction_threshold": False}.get(key, default)

    config = LCMConfig.from_plugin_context(_Ctx())
    assert config.enforce_compaction_threshold is False
    assert config.config_sources["enforce_compaction_threshold"] == (
        "plugin_config:enforce_compaction_threshold"
    )
