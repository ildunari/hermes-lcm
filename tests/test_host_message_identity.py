"""A resume never stores a host message twice, and never skips one it has not stored.

Shapes taken from two real chats. Hermes compacted Buffy's chat itself
(``/compress``), so the replay opened with a host summary LCM did not know.
Quickfire's chat held a request the host had annotated for the model and saved
without the note. In both, matching by text stopped early and every resume
stored the rest of the window again.

Hermes gives each message a random ``message_uid`` and keeps it across restarts
and compactions. LCM records it with a digest of the content, and skips a row
only when that same message with that same content is already in the session.
"""

from copy import deepcopy

import pytest

from hermes_lcm import escalation
from hermes_lcm.db_bootstrap import classify_version_mismatch
from hermes_lcm.store import MESSAGE_UID_TABLE, host_message_identity

from .test_resume_replay_dedupe import BASE, CHAT, SID, _config, _engine, _expected, _host_view, _resume, _stored, _tool_turn

LIVE = BASE + 0.25
SUMMARY = (
    "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted into the summary below.\n\nWork so far.\n\n"
    "--- END OF CONTEXT SUMMARY — respond to the message below, not the summary above ---"
)


def _ids(messages, prefix="m"):
    """The same messages, each with a host ID of its own."""
    return [dict(m, message_uid=f"{prefix}{i}") for i, m in enumerate(deepcopy(messages))]


def _turn(k):
    return _ids(_tool_turn(k, user=f"Request {k}", stamp=LIVE + 100 * k), prefix=f"t{k}-")


def _chat(tmp_path, turns=8):
    """A chat ingested live. Returns (config, messages)."""
    cfg = _config(tmp_path)
    messages = [m for k in range(1, turns + 1) for m in _turn(k)]
    _resume(cfg, tmp_path, messages)
    return cfg, messages


def _summary(**extra):
    return {"role": "user", "content": SUMMARY, "timestamp": LIVE + 400, "message_uid": "summary",
            "_compressed_summary": True, **extra}


def test_several_resumes_after_a_host_compaction_add_only_new_turns(tmp_path):
    cfg, messages = _chat(tmp_path)
    window, expected = messages[-12:], _stored(cfg, tmp_path) + _expected([_summary()])
    for k in range(20, 25):
        window = window + _turn(k)
        expected = expected + _expected(_turn(k))
        after = _resume(cfg, tmp_path, [_summary(), *_host_view(window)])
        assert sorted(after) == sorted(expected)


def test_a_message_the_host_saved_differently_is_stored_once_more_and_no_further(tmp_path):
    """An image or a note leaves the live row and the replayed row with different content."""
    cfg = _config(tmp_path)
    live = [m for k in range(1, 7) for m in _turn(k)]
    replay = deepcopy(live)
    live[4]["content"] += "\n\n[Check these results against your last answer.]"
    live[8]["content"] = [{"type": "text", "text": "Request 3"},
                          {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]
    replay[8]["content"] = "Request 3\n[screenshot]"
    before = _resume(cfg, tmp_path, live)
    first = _resume(cfg, tmp_path, _host_view(replay))
    assert first[:len(before)] == before
    assert sorted(first[len(before):]) == sorted(_expected([replay[4], replay[8]]))
    for k in range(20, 23):
        replay = replay + _turn(k)
        first = first + _expected(_turn(k))
        assert _resume(cfg, tmp_path, _host_view(replay)) == first


def test_chat_stored_before_ids_were_recorded_repeats_at_most_once(tmp_path):
    cfg = _config(tmp_path)
    messages = [m for k in range(1, 9) for m in _turn(k)]
    engine = _engine(cfg, tmp_path)
    engine._store.append_batch(SID, deepcopy(messages), conversation_id=CHAT, source="desktop")
    engine.shutdown()
    window = [_summary(), *_host_view(messages[-12:])]
    stored = _resume(cfg, tmp_path, window)
    for k in range(20, 23):
        window = window + _host_view(_turn(k))
        stored = stored + _expected(_turn(k))
        assert _resume(cfg, tmp_path, window) == stored


# -- nothing new is ever skipped ----------------------------------------------

def _added(tmp_path, stored, replay):
    cfg = _config(tmp_path)
    before = _resume(cfg, tmp_path, stored)
    after = _resume(cfg, tmp_path, [_summary(), *replay])
    assert after[:len(before)] == before
    return after[len(before):]


@pytest.mark.parametrize("part", [slice(0, 4), slice(1, 3), slice(3, 4), slice(0, 1), slice(1, 2)],
                         ids=["whole-turn", "tool-pair", "reply", "request", "unfinished-call"])
def test_an_identical_message_with_its_own_id_is_kept(tmp_path, part):
    """Same text, time and call IDs: only the host ID says it happened again."""
    turn = _turn(1)
    again = [dict(m, message_uid=f"new-{m['message_uid']}") for m in turn[part]]
    assert _added(tmp_path, turn, [*turn, *again])[-len(again):] == _expected(again)


@pytest.mark.parametrize("change", [
    {"content": "Request 1, edited"}, {"content": "Request 1\n[screenshot]"}, {"content": SUMMARY + "\n\nRequest 1"},
], ids=["edit", "image", "folded-into-summary"])
def test_changed_content_under_the_same_id_is_kept(tmp_path, change):
    turn = _turn(1)
    changed = dict(turn[0], **change)
    assert _expected([changed])[0] in _added(tmp_path, turn, [changed, *turn[1:]])


@pytest.mark.parametrize("uid", [None, "", 7, ["m0"], "\ud800"], ids=["none", "empty", "number", "list", "surrogate"])
def test_a_message_without_a_usable_id_is_kept(tmp_path, uid):
    turn = _turn(1)
    unknown = [dict(m, message_uid=uid) for m in turn]
    assert _added(tmp_path, unknown, unknown)[-4:] == _expected(turn)


def test_a_second_send_merged_into_the_same_request_is_kept(tmp_path):
    turn = _turn(1)
    first = dict(turn[0], content="A\n\nB", _absorbed_message_uids=["b1"])
    second = dict(first, _absorbed_message_uids=["b2"])
    assert _expected([second])[0] in _added(tmp_path, [first, *turn[1:]], [second, *turn[1:]])


def test_different_secrets_that_redact_to_the_same_text_are_both_kept(tmp_path):
    cfg = _config(tmp_path, sensitive_patterns_enabled=True, sensitive_patterns=["password_assignment"])
    turn = _turn(1)
    before = _resume(cfg, tmp_path, [dict(turn[0], content="password=hunter2aaaa"), *turn[1:]])
    after = _resume(cfg, tmp_path, [_summary(), dict(turn[0], content="password=hunter2bbbb"), *turn[1:]])
    assert "hunter2" not in str(after)
    assert len([k for k in after if k[0] == "user" and "password" in k[3].lower()]) == 2, (before, after)


def test_an_edit_is_not_dropped_through_its_old_ignored_text(tmp_path):
    turn = _turn(1)
    _resume(_config(tmp_path), tmp_path, [dict(turn[0], content="heartbeat ping"), *turn[1:]])
    cfg = _config(tmp_path, ignore_message_patterns=["^heartbeat"])
    edited = dict(turn[0], content="A real question")
    assert _expected([edited])[0] in _resume(cfg, tmp_path, [_summary(), edited, *turn[1:]])


def test_a_file_backed_result_has_no_identity():
    marker = ("<persisted-output>\nThis tool result was too large (1,082 characters, 1.0 KB).\n"
              "Full output saved to: /tmp/x/call.txt\nPreview (first 5 chars):\nabcde\n...\n</persisted-output>")
    assert host_message_identity({"role": "tool", "message_uid": "a", "tool_call_id": "x", "content": marker}) is None


def test_mapping_falls_back_to_text_order_unless_every_row_is_known(tmp_path):
    cfg = _config(tmp_path)
    done, again, late = ({"role": "assistant", "content": "Done", "message_uid": "a"},
                         {"role": "user", "content": "Again", "message_uid": "b", "timestamp": LIVE},
                         {"role": "assistant", "content": "Done", "message_uid": "c"})
    engine = _engine(cfg, tmp_path)
    try:
        ids = [host_message_identity(m) for m in (done, again)] + [None]
        rows = engine._store._append_protected_batch(SID, [done, again, late], conversation_id=CHAT, host_ids=ids)
        assert engine._get_store_ids_for_messages([again, late]) == rows[1:]
    finally:
        engine.shutdown()


def test_another_session_or_chat_does_not_count(tmp_path):
    cfg, messages = _chat(tmp_path, turns=2)
    engine = _engine(cfg, tmp_path)
    try:
        known, find = [host_message_identity(m) for m in messages], engine._store.store_ids_by_host_identity
        assert len(find(SID, CHAT, known)) == len(known)
        assert find("other", CHAT, known) == {} == find(SID, "other chat", known)
    finally:
        engine.shutdown()


def test_a_deleted_row_is_stored_again(tmp_path):
    cfg, messages = _chat(tmp_path, turns=3)
    engine = _engine(cfg, tmp_path)
    engine._store._conn.execute("DELETE FROM messages WHERE content = 'Request 2'")
    engine._store._conn.commit()
    engine.shutdown()
    after = _resume(cfg, tmp_path, [_summary(), *_host_view(messages)])
    assert _expected(messages[4:5])[0] in after


# -- compaction still knows which rows it summarized ---------------------------

def test_compaction_after_an_out_of_order_row_keeps_full_lineage(tmp_path, monkeypatch):
    monkeypatch.setattr(escalation, "_call_llm_for_summary", lambda *a, **k: "CONDENSED stub")
    cfg = _config(tmp_path)
    messages = [m for k in range(1, 13) for m in _turn(k)]
    live = deepcopy(messages)
    live[8]["content"] += "\n\n[a note for the model]"
    _resume(cfg, tmp_path, live)
    replay = _host_view(messages)
    _resume(cfg, tmp_path, replay)  # appends the clean copy of request 3 at the end
    engine = _engine(cfg, tmp_path)
    try:
        mapped = engine._get_store_id_map_for_messages(replay)
        assert len(mapped) == len(replay) and len(set(mapped.values())) == len(replay)
        active = engine.compress(replay, current_tokens=50_000)
        kept = {m.get("message_uid") for m in active}
        summarized = {mapped[id(m)] for m in replay if m["message_uid"] not in kept}
        covered = {i for node in engine._dag.get_session_nodes(SID) if node.source_type == "messages" for i in node.source_ids}
        assert summarized and summarized <= covered
    finally:
        engine.shutdown()
    before = _stored(cfg, tmp_path)
    assert _resume(cfg, tmp_path, [*active, *_turn(30)]) == before + _expected(_turn(30))


# -- storage -------------------------------------------------------------------

def test_the_side_table_does_not_make_the_database_look_newer(tmp_path):
    cfg, _ = _chat(tmp_path, turns=1)
    engine = _engine(cfg, tmp_path)
    try:
        conn = engine._store._conn
        assert conn.execute(f"SELECT COUNT(*) FROM {MESSAGE_UID_TABLE}").fetchone()[0] == 4
        assert "newer" not in classify_version_mismatch(conn)
    finally:
        engine.shutdown()


def test_identity_covers_what_was_said_and_not_the_clock():
    msg = {"role": "assistant", "content": None, "message_uid": "a", "timestamp": 1.5,
           "tool_calls": [{"id": "x", "function": {"name": "f", "arguments": "{}"}}]}
    same = dict(msg, content="", timestamp=9.0, _db_persisted=True)
    assert host_message_identity(msg) == host_message_identity(same)
    for change in ({"content": "x"}, {"role": "user"}, {"tool_calls": None}, {"tool_call_id": "x"}, {"message_uid": "b"}):
        assert host_message_identity(dict(msg, **change)) != host_message_identity(msg)
    assert host_message_identity(dict(msg, content=object())) is None
    assert host_message_identity(dict(msg, content="\ud800"))
