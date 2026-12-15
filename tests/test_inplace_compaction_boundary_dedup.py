"""An in-place compaction boundary must not store any message twice (upstream #645).

Hermes closes an in-place (same session id) compaction with
``on_session_end(sid, <pre-compaction list>)`` and then
``on_session_start(sid, boundary_reason="compression", old_session_id=sid)``,
and continues with the list compress() returned.  compress() has already
stored the whole pre-compaction list and rebased the ingest cursor to the
shorter returned list.  The session-end flush used to slice the long list at
that short cursor, re-storing its tail, and left the cursor at the long length,
so the next appended messages were silently skipped.
"""

import json
import types

import pytest

from hermes_lcm import escalation
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

SID = "inplace-boundary-session"


def _stub_leaf(self, chunk, focus_topic=None, deadline=None):
    tokens = sum(len(str(m.get("content") or "")) for m in chunk) // 4
    return list(chunk), tokens, "LEAF stub summary", 1, 1


def _tool_pair(k: int) -> list[dict]:
    body = "\n".join(f"BLOCK {k:02d} LINE {j:02d} " + "abcdefghij" * 9 for j in range(1, 61))
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"call_{k}",
                    "type": "function",
                    "function": {"name": "terminal", "arguments": json.dumps({"command": f"part {k}"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": f"call_{k}", "content": body},
    ]


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(escalation, "_call_llm_for_summary", lambda *a, **k: "CONDENSED stub")
    config = LCMConfig(
        database_path=str(tmp_path / "lcm.db"),
        large_output_externalization_path=str(tmp_path / "home" / "externalized"),
        context_threshold=0.05,
        fresh_tail_count=6,
        leaf_chunk_tokens=1500,
        dynamic_leaf_chunk_enabled=False,
    )
    instance = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    instance._summarize_leaf_chunk_with_rescue = types.MethodType(_stub_leaf, instance)
    instance.update_model(
        model="claude-opus-4-1", context_length=200_000, provider="anthropic",
        base_url="", api_key="", api_mode="anthropic_messages",
    )
    instance.on_session_start(SID, platform="cli")
    try:
        yield instance
    finally:
        instance.shutdown()


def _stored_keys(engine: LCMEngine) -> list[str]:
    return [
        f"{row['role']}|{row.get('tool_call_id') or ''}|{row.get('tool_calls') or ''}|{(row.get('content') or '')[:40]}"
        for row in engine._store.get_session_messages(SID, limit=10_000)
    ]


def _drive_host_sequence(engine: LCMEngine, pairs: int) -> tuple[int, int]:
    """Run the host's per-turn ingest and in-place compaction boundary sequence."""
    messages: list[dict] = [{"role": "user", "content": "Compaction test."}]
    sent = 1
    compactions = 0
    for k in range(1, pairs + 1):
        messages.extend(_tool_pair(k))
        sent += 2
        engine.ingest(messages)
        tokens = sum(len(str(m.get("content") or "")) for m in messages) // 4 + 2000
        if engine.should_compress(tokens):
            before = list(messages)
            messages = engine.compress(messages, current_tokens=tokens)
            compactions += 1
            engine.on_session_end(SID, before)
            engine.on_session_start(SID, boundary_reason="compression", old_session_id=SID, platform="cli")
            engine.ingest(messages)
    engine.on_session_end(SID, messages)
    return sent, compactions


def test_inplace_compaction_boundaries_store_every_message_exactly_once(engine):
    sent, compactions = _drive_host_sequence(engine, pairs=14)
    assert compactions >= 2, "the fixture must cross several compactions"
    keys = _stored_keys(engine)
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    assert duplicates == []
    assert len(keys) == sent


@pytest.mark.parametrize("replacement", ["different question", "question 9"])
def test_rewind_after_extended_compaction_only_stores_current_turn(engine, replacement):
    messages = []
    for i in range(10):
        messages.append({"role": "user", "content": f"question {i}"})
        messages.append({"role": "assistant", "content": f"answer {i} " + "old data " * 800})
    engine.ingest(messages)
    active = engine.compress(messages, current_tokens=50_000)
    assert 2 < len(active) < len(messages)
    engine.on_session_end(SID, messages)
    # The host counted an extra continuity note. A rewind removes that note
    # and the last exchange, leaving the summary and the earlier turns intact.
    engine.on_session_start(
        SID, boundary_reason="compression", old_session_id=SID, platform="cli",
        in_place=True, active_message_count=len(active) + 1,
    )
    assert active[-2]["content"] == "question 9"
    before = _stored_keys(engine)
    request = active[:-2] + [{"role": "user", "content": replacement}]
    engine.begin_turn_request(request)
    engine.ingest(request)
    engine.ingest(request)
    assert _stored_keys(engine) == before + [f"user|||{replacement}"]


def test_boundary_marker_never_swallows_messages_compress_never_saw(engine):
    """A session end with a different list than compress() consumed takes the normal flush.

    The marker is a dedupe shortcut only for the exact pre-compaction list;
    it must never cause a later message to be dropped.
    """
    messages: list[dict] = [{"role": "user", "content": "Compaction test."}]
    for k in range(1, 6):
        messages.extend(_tool_pair(k))
    engine.ingest(messages)
    compressed = engine.compress(messages, current_tokens=50_000)
    assert len(compressed) < len(messages)
    later = list(messages) + [{"role": "user", "content": "late message after compress"}]
    engine.on_session_end(SID, later)
    keys = _stored_keys(engine)
    assert sum(1 for key in keys if "late message after compress" in key) == 1
    assert getattr(engine, "_compress_boundary_marker", None) is None


@pytest.mark.parametrize("orphan", [False, True], ids=["exact-replay", "trailing-store-only-orphan"])
def test_resume_after_compaction_replays_without_new_rows(engine, tmp_path, monkeypatch, orphan):
    """A fresh engine (gateway restart / cache eviction) re-binding a compacted session.

    The host replays [summary scaffold + fresh tail]; every row of that tail is
    already stored, so the resume must add nothing (#599/#631 resume shape).
    """
    from .test_verified_replay_prefix import _persisted_result

    if orphan:
        engine._config.large_output_externalization_enabled = True
        _, _, marker = _persisted_result(tmp_path, monkeypatch, "call_7")
    messages: list[dict] = [{"role": "user", "content": "Compaction test."}]
    for k in range(1, 9):
        messages.extend(_tool_pair(k))
        if orphan and k == 7:
            # The host keeps a file marker between two ordinary tool pairs.
            messages[-1]["content"] = marker
        engine.ingest(messages)
    before = list(messages)
    messages = engine.compress(messages, current_tokens=50_000)
    assert len(messages) < len(before)
    if orphan:
        assert messages[-3]["content"] == marker
        assert any("tool|call_7||[Externalized tool output:" in key for key in _stored_keys(engine))
    engine.on_session_end(SID, before)
    engine.on_session_start(SID, boundary_reason="compression", old_session_id=SID, platform="cli")
    engine.ingest(messages)
    # A store-only row the replay never carries (orphan-recovery tool row,
    # background review row, an earlier missed replay).  It breaks the
    # exact stored-suffix proof, which is what made resumes re-append.
    if orphan:
        engine._store.append(
            SID, {"role": "tool", "tool_call_id": "orphan_recovered", "content": "store-only row"},
            conversation_id=engine._conversation_id or "",
        )
    stored = len(_stored_keys(engine))
    replay = json.loads(json.dumps(messages))
    engine.shutdown()

    for _ in range(3):  # each resume used to append the whole fresh tail again
        resumed = LCMEngine(config=engine._config, hermes_home=str(tmp_path / "home"))
        try:
            resumed.on_session_start(SID, platform="cli")
            resumed.ingest(json.loads(json.dumps(replay)))
            assert len(_stored_keys(resumed)) == stored
        finally:
            resumed.shutdown()


def test_resume_through_protected_content_and_pending_request(engine, tmp_path, monkeypatch):
    from .test_verified_replay_prefix import _persisted_result, _turn

    _, _, marker = _persisted_result(tmp_path, monkeypatch, "call-2-a")
    tail = _turn(1) + _turn(2) + _turn(3)
    tail[6]["content"] = marker
    # The host restarts its call counter on the next request.
    tail[9]["tool_calls"][0]["id"] = tail[10]["tool_call_id"] = "call-1-a"
    tail[9]["tool_calls"][0]["function"]["arguments"] = '{"page":2}'
    tail[8]["content"] = "data:image/png;base64," + "QUJD" * 1400
    tail.insert(9, {"role": "user", "content": "password = " + "synthetic" * 2})
    tail.append({"role": "user", "content": "Which file was it?"})
    engine._config.large_output_externalization_enabled = True
    engine._config.sensitive_patterns_enabled = True
    engine._config.fresh_tail_count = len(tail)
    messages = [msg for i in range(9) for msg in _tool_pair(i)] + tail
    engine.ingest(messages)
    active = engine.compress(messages, current_tokens=50_000)
    engine.on_session_end(SID, messages)
    engine.on_session_start(SID, boundary_reason="compression", old_session_id=SID, platform="cli")
    before = _stored_keys(engine)
    assert len(before) == len(messages) and active[-len(tail) + 6]["content"] == marker
    assert "ingest payload" in before[-len(tail) + 8] and "sensitive redaction" in before[-len(tail) + 9]
    assert engine._is_replayed_context_scaffold_message(active[0]) and active[-1] == tail[-1]
    engine.shutdown()
    resumed = LCMEngine(config=engine._config, hermes_home=str(tmp_path / "home"))
    try:
        resumed.on_session_start(SID, platform="cli")
        resumed.ingest(active)
        assert _stored_keys(resumed) == before
    finally:
        resumed.shutdown()


def test_resume_with_identical_calls_around_a_saved_result(engine, tmp_path, monkeypatch):
    from .test_verified_replay_prefix import _persisted_result, _turn

    _, _, marker = _persisted_result(tmp_path, monkeypatch, "call-1-a")
    tail = _turn(1) + _turn(1) + _turn(1)
    tail[5]["tool_calls"][0]["function"]["arguments"] = '{"command":"build"}'
    tail[6]["content"] = marker
    engine._config.large_output_externalization_enabled = True
    engine._config.fresh_tail_count = len(tail)
    messages = [msg for i in range(9) for msg in _tool_pair(i)] + tail
    engine.ingest(messages)
    active = engine.compress(messages, current_tokens=50_000)
    engine.on_session_end(SID, messages)
    engine.on_session_start(SID, boundary_reason="compression", old_session_id=SID, platform="cli")
    before = _stored_keys(engine)
    assert active[-len(tail):] == tail and engine._is_replayed_context_scaffold_message(active[0])
    assert "[Externalized tool output:" in before[-6]
    engine.shutdown()
    resumed = LCMEngine(config=engine._config, hermes_home=str(tmp_path / "home"))
    try:
        resumed.on_session_start(SID, platform="cli")
        # The fourth identical turn is new; only the first three are durable.
        resumed.ingest(active + _turn(1))
        assert _stored_keys(resumed) == before + before[-4:]
    finally:
        resumed.shutdown()


def test_boundary_marker_expires_when_compacted_context_is_adopted(engine):
    """A same-ID start without a preceding end adopts compress()'s list.

    The marker must not outlive that adoption: if the next turn's ingests are
    lost (e.g. a transient writer lock), a regrown list of the same length that
    happens to end in a repeated message must still be flushed at session end.
    """
    messages: list[dict] = [{"role": "user", "content": "Compaction test."}]
    for k in range(1, 9):
        messages.extend(_tool_pair(k))
    messages.extend([{"role": "user", "content": "continue"}, {"role": "assistant", "content": "OK"}])
    engine.ingest(messages)
    compressed = engine.compress(messages, current_tokens=50_000)
    assert len(compressed) < len(messages)
    engine.on_session_start(SID, boundary_reason="compression", old_session_id=SID, platform="cli")

    regrown = list(compressed)
    n = 0
    while len(regrown) < len(messages) - 2:
        n += 1
        regrown.append({"role": "user", "content": f"filler question {n}"})
    regrown.extend([{"role": "user", "content": "new turn after adoption"}, {"role": "assistant", "content": "OK"}])
    assert len(regrown) == len(messages)
    # The next turn's ingests never landed; only the session-end flush can store it.
    engine.on_session_end(SID, regrown)
    keys = _stored_keys(engine)
    assert sum(1 for key in keys if "new turn after adoption" in key) == 1


@pytest.mark.parametrize("notify,tool_tail", [(False, False), (True, True)])
def test_rewind_immediately_after_compaction_only_appends_replacement(engine, notify, tool_tail):
    messages = []
    for i in range(10):
        messages.append({"role": "user", "content": f"question {i}"})
        if tool_tail:
            messages.extend(_tool_pair(i))
        messages.append({"role": "assistant", "content": f"answer {i} " + "old data " * 800})
    engine.ingest(messages)
    active = engine.compress(messages, current_tokens=50000)
    assert len(active) < len(messages)
    if notify:
        engine.on_session_end(SID, messages)
        engine.on_session_start(SID, boundary_reason="compression", old_session_id=SID, platform="cli")
    # Replace the last user turn with a new occurrence of the very same question.
    index = next(i for i in reversed(range(len(active))) if active[i]["content"] == "question 9")
    assert index > 1 and index < len(active) - 1
    rewind = active[:index] + [dict(active[index])]
    before = _stored_keys(engine)
    engine.begin_turn_request(rewind)
    engine.ingest(rewind)
    assert _stored_keys(engine) == before + ["user|||question 9"]


def test_new_tool_turn_cannot_match_rows_behind_compaction_frontier(engine, tmp_path):
    repeated = [
        {"role": "user", "content": "check"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "terminal:0", "type": "function", "function": {"name": "terminal", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "terminal:0", "content": "ok"},
        {"role": "assistant", "content": "done"},
    ]
    messages = [{"role": "user", "content": "start"}, *_tool_pair(0), *repeated]
    for k in range(1, 9):
        messages.extend(_tool_pair(k))
    engine.ingest(messages)
    shortened = engine.compress(messages, current_tokens=50000)
    scaffold = [msg for msg in shortened if engine._is_replayed_context_scaffold_message(msg)]
    assert scaffold
    before = _stored_keys(engine)
    engine.shutdown()
    resumed = LCMEngine(config=engine._config, hermes_home=str(tmp_path / "home"))
    try:
        resumed.on_session_start(SID, platform="cli")
        assert resumed._last_compacted_store_id >= 7
        # Some hosts generate the same call ID for the first tool in each turn.
        later = [dict(msg, timestamp=1700100000 + i, message_uid=f"new-{i}", _db_persisted=True)
                 for i, msg in enumerate(repeated)]
        resumed.ingest(scaffold + later)
        assert _stored_keys(resumed) == before + before[3:7]
    finally:
        resumed.shutdown()
