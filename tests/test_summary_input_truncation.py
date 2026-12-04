"""Summarizer input bounds: user text is never cut; long assistant/tool text
keeps a proportional head/tail and a pointer to the full stored row."""

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.escalation import _build_l1_prompt, _build_l2_prompt


def _engine(tmp_path, **overrides):
    config = LCMConfig(
        database_path=str(tmp_path / "lcm.db"),
        large_output_externalization_enabled=False,
        **overrides,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    engine.on_session_start("trunc-session", platform="cli", context_length=200_000)
    return engine


def test_user_messages_are_never_truncated(tmp_path):
    engine = _engine(tmp_path, summary_input_max_chars=1000)
    try:
        content = "REQ-START " + ("u" * 50_000) + " REQ-END"
        serialized = engine._serialize_messages([{"role": "user", "content": content}])
        assert content in serialized
        assert "truncated" not in serialized
    finally:
        engine.shutdown()


def test_assistant_under_default_limit_is_not_truncated(tmp_path):
    engine = _engine(tmp_path)
    try:
        content = "a" * 11_000
        serialized = engine._serialize_messages([{"role": "assistant", "content": content}])
        assert content in serialized
    finally:
        engine.shutdown()


def test_long_assistant_and_tool_use_proportional_cut_with_store_pointer(tmp_path):
    engine = _engine(tmp_path, summary_input_max_chars=1000)
    try:
        assistant = {"role": "assistant", "content": "HEAD" + ("a" * 5000) + "TAIL"}
        tool = {"role": "tool", "tool_call_id": "call_1", "content": "THEAD" + ("t" * 5000) + "TTAIL"}
        store_ids = engine._store.append_batch("trunc-session", [assistant, tool], [1, 1])
        engine._current_compress_store_ids_by_message_id = {
            id(assistant): store_ids[0],
            id(tool): store_ids[1],
        }
        serialized = engine._serialize_messages([assistant, tool])
        assert f"lcm_expand(store_id={store_ids[0]})" in serialized
        assert f"lcm_expand(store_id={store_ids[1]})" in serialized
        assert "[LCM source truncated: 4008 of 5008 chars omitted" in serialized
        assert serialized.count("[LCM source truncated:") == 2
        assistant_part = serialized.split("[TOOL RESULT")[0]
        head, _, tail = assistant_part.partition("[LCM source truncated:")
        # 70/30 head/tail split of the 1000-char budget.
        assert head.split("[ASSISTANT]: ", 1)[1].rstrip("\n.") .startswith("HEAD")
        assert len(head.split("[ASSISTANT]: ", 1)[1].rstrip("\n.")) == 700
        assert tail.rstrip().endswith("TAIL")
    finally:
        engine.shutdown()


def test_truncation_marker_without_store_lineage_still_flags_source(tmp_path):
    engine = _engine(tmp_path, summary_input_max_chars=1000)
    try:
        serialized = engine._serialize_messages([{"role": "assistant", "content": "x" * 3000}])
        assert "[LCM source truncated:" in serialized
        assert "retained in the LCM message store" in serialized
    finally:
        engine.shutdown()


def test_summary_prompts_tell_model_to_keep_pointer_markers():
    for messages in (
        _build_l1_prompt("src", 500, 0),
        _build_l2_prompt("src", 500),
    ):
        system = messages[0]["content"]
        assert "[LCM source truncated:" in system
        assert "pointer" in system


def test_summary_input_max_chars_env(monkeypatch):
    monkeypatch.setenv("LCM_SUMMARY_INPUT_MAX_CHARS", "5000")
    assert LCMConfig.from_env().summary_input_max_chars == 5000
    monkeypatch.delenv("LCM_SUMMARY_INPUT_MAX_CHARS")
    assert LCMConfig.from_env().summary_input_max_chars == 12_000
