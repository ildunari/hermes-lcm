"""A resume never stores a host message twice, and never skips one it has not stored.

Shapes taken from two real chats. Hermes compacted Buffy's chat itself
(``/compress``), so the replay opened with a host summary LCM did not know.
Quickfire's chat held a request the host had annotated for the model and saved
without the note. In both, matching by text stopped early and every resume
stored the rest of the window again.

Hermes gives each message a random ``message_uid`` and keeps it across restarts
and compactions. LCM records it with a digest of the content. On a resume it
moves the cursor only over an unbroken run of messages that equals the newest
stored rows one for one. An affected chat repeats its window once, then never.
"""

import json
import random
import threading
from copy import deepcopy
from dataclasses import replace

import pytest

from hermes_lcm import command, message_patterns, tools
from hermes_lcm.command import _delete_clean_candidates_atomically
from hermes_lcm.dag import SummaryNode
from hermes_lcm.db_bootstrap import classify_version_mismatch
from hermes_lcm.engine import LCMEngine
from hermes_lcm.externalize import maybe_externalize_tool_output
from hermes_lcm.ingest_protection import extract_all_externalized_payload_refs
from hermes_lcm.reconcile import host_message_identity
from hermes_lcm.store import MESSAGE_UID_TABLE
from hermes_lcm.tokens import count_message_tokens

from .test_lcm_core import _FakeTimeoutRegexEngine
from .test_resume_replay_dedupe import BASE, CHAT, SID, _config, _engine, _expected, _host_view, _resume, _stored, _tool_turn

LIVE = BASE + 0.25
SUMMARY = (
    "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted into the summary below.\n\nWork so far.\n\n"
    "--- END OF CONTEXT SUMMARY — respond to the message below, not the summary above ---"
)


def _ids(messages, prefix="m"):
    """The same messages, each with a host ID of its own."""
    return [dict(m, message_uid=f"{prefix}{i}") for i, m in enumerate(deepcopy(messages))]


def _check(engine, messages, cursor, view=None):
    """The first message a resume would store, or the end."""
    to_store = engine._messages_to_store(
        messages, cursor, replay_messages=view or messages, ignored=[False] * len(messages), resumed=True)
    return to_store[0] if to_store else len(messages)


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


@pytest.fixture
def ignore_rules(monkeypatch):
    """Ignore rules need the optional ``regex`` package; without it they are off."""
    monkeypatch.setattr(message_patterns, "_regex_engine", _FakeTimeoutRegexEngine)


def _settles(cfg, tmp_path, window):
    """One resume may repeat rows; every later one adds exactly the new turn."""
    before = _stored(cfg, tmp_path)
    stored = _resume(cfg, tmp_path, window)
    assert stored[:len(before)] == before
    for k in range(20, 25):
        window = window + _host_view(_turn(k))
        stored = stored + _expected(_turn(k))
        assert _resume(cfg, tmp_path, window) == stored


def test_resumes_after_a_host_compaction(tmp_path):
    cfg, messages = _chat(tmp_path)
    _settles(cfg, tmp_path, [_summary(), *_host_view(messages[-12:])])


def test_resumes_after_messages_the_host_saved_differently(tmp_path):
    """An image or a note leaves the live row and the replayed row with different content."""
    cfg = _config(tmp_path)
    live = [m for k in range(1, 7) for m in _turn(k)]
    replay = deepcopy(live)
    live[4]["content"] += "\n\n[Check these results against your last answer.]"
    live[8]["content"] = [{"type": "text", "text": "Request 3"},
                          {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]
    replay[8]["content"] = "Request 3\n[screenshot]\n<context>added by the host</context>"
    _resume(cfg, tmp_path, live)
    _settles(cfg, tmp_path, _host_view(replay))


def test_a_live_image_and_its_saved_text_are_different_content():
    """Compaction cannot map the saved text to the image row, so the text is stored too."""
    parts = [{"type": "text", "text": "Shot"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]
    live = {"role": "user", "message_uid": "a", "content": parts}
    assert host_message_identity(live) != host_message_identity(dict(live, content="Shot\n[screenshot]"))


@pytest.mark.parametrize("last", ["Continue", "password=hunter2aaaa"], ids=["plain", "redacted"])
def test_a_retried_request_is_kept_when_the_store_holds_no_duplicates(tmp_path, last):
    """The redacted case turns redaction on after the first resume."""
    cfg = _config(tmp_path)
    chat = _ids([{"role": "user", "content": "Start", "timestamp": LIVE}, {"role": "assistant", "content": "Ready"},
                 {"role": "user", "content": last, "timestamp": LIVE + 10}])
    _resume(cfg, tmp_path, chat[:1])
    engine = _engine(cfg, tmp_path)
    engine.ingest(_host_view(chat[:1]))
    engine.shutdown()
    if last != "Continue":
        cfg = _config(tmp_path, sensitive_patterns_enabled=True, sensitive_patterns=["password_assignment"])
        engine = _engine(cfg, tmp_path)
        engine.ingest(_host_view(chat[:1]))
    else:
        engine = _engine(cfg, tmp_path)
        engine.ingest(_host_view(chat[:1]))
    engine.ingest(_host_view(chat))
    engine.shutdown()
    before = _stored(cfg, tmp_path)
    retry = dict(chat[2], message_uid="retry", timestamp=LIVE + 90)
    after = _resume(cfg, tmp_path, [*_host_view(chat[:2]), retry])
    assert after[:len(before)] == before and len(after) > len(before)
    assert after[-1] == before[-1]  # the same text, stored again


def test_the_check_never_steps_back_into_the_summary_scaffold(tmp_path):
    cfg, messages = _chat(tmp_path, turns=1)
    scaffold = {"role": "user", "message_uid": "s", "content": "[Current user objective preserved from compacted history]\nGo"}
    engine = _engine(cfg, tmp_path)
    try:
        new = {"role": "user", "content": "new", "message_uid": "n"}
        assert _check(engine, [scaffold, new], 1) == 1
        assert _check(engine, [scaffold, new], 2) == 1
    finally:
        engine.shutdown()


def test_a_quarantined_reply_that_opens_like_a_scaffold_is_not_passed(tmp_path):
    cfg, messages = _chat(tmp_path, turns=1)
    scaffold = {"role": "user", "content": "[Current user objective preserved from compacted history]\nGo"}
    loop = {"role": "assistant", "message_uid": "loop", "content": scaffold["content"] * 50}
    view = [scaffold, {"role": "assistant", "content": "[quarantined]"}, *messages]
    engine = _engine(cfg, tmp_path)
    try:
        assert _check(engine, [scaffold, loop, *messages], 1, view) == 1
        assert _check(engine, [scaffold, *messages], 1) == 5
    finally:
        engine.shutdown()


def test_undo_then_the_same_request_again_is_kept(tmp_path):
    cfg = _config(tmp_path)
    chat = _ids([{"role": "user", "content": "Start", "timestamp": LIVE}, {"role": "assistant", "content": "Ready"},
                 {"role": "user", "content": "Continue", "timestamp": LIVE + 10}])
    _resume(cfg, tmp_path, chat)
    before = _resume(cfg, tmp_path, _host_view(chat[:2]))
    again = dict(chat[2], message_uid="again", timestamp=LIVE + 90)
    assert _resume(cfg, tmp_path, [*_host_view(chat[:2]), again]) == before + _expected([again])


@pytest.mark.parametrize("damage", ["none", "missing", "truncated", "other-json"])
def test_rows_whose_payload_file_is_unusable_do_not_count(tmp_path, damage):
    cfg = _config(tmp_path, large_output_externalization_enabled=True, large_output_externalization_threshold_chars=500)
    messages = _turn(1)
    _resume(cfg, tmp_path, messages)
    engine = _engine(cfg, tmp_path)
    try:
        stored = engine._store.get_session_messages(SID)
        refs = [ref for row in stored for ref in extract_all_externalized_payload_refs(row["content"] or "")]
        files = [f for f in tmp_path.rglob("*.json") if f.name in refs]
        assert files
        for file in files:
            if damage == "missing":
                file.unlink()
            elif damage != "none":
                file.write_text(file.read_text()[:60] if damage == "truncated" else "{}")
        assert _check(engine, messages, 0) == (len(messages) if damage == "none" else 2)
    finally:
        engine.shutdown()


def test_only_the_new_message_in_a_gap_is_stored(tmp_path):
    cfg, messages = _chat(tmp_path, turns=3)
    engine = _engine(cfg, tmp_path)
    try:
        gap = [*messages[:5], {"role": "user", "content": "new", "message_uid": "n"}, *messages[5:]]
        assert _check(engine, gap, 2) == 5
        assert _check(engine, gap, 6) == 5  # the text match had passed the new message
        assert _check(engine, messages[:-1], 1) == 11  # a row the replay lacks says nothing about the others
    finally:
        engine.shutdown()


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


def test_an_edit_is_not_dropped_through_its_old_ignored_text(tmp_path, ignore_rules):
    turn = _turn(1)
    _resume(_config(tmp_path), tmp_path, [dict(turn[0], content="heartbeat ping"), *turn[1:]])
    cfg = _config(tmp_path, ignore_message_patterns=["^heartbeat"])
    edited = dict(turn[0], content="A real question")
    assert _expected([edited])[0] in _resume(cfg, tmp_path, [_summary(), edited, *turn[1:]])


def test_a_file_backed_result_proves_nothing_about_its_content():
    marker = ("<persisted-output>\nThis tool result was too large (1,082 characters, 1.0 KB).\n"
              "Full output saved to: /tmp/x/call.txt\nPreview (first 5 chars):\nabcde\n...\n</persisted-output>")
    assert host_message_identity({"role": "tool", "message_uid": "a", "tool_call_id": "x", "content": marker}) == ("a", "")


def test_another_session_or_chat_does_not_count(tmp_path):
    cfg, messages = _chat(tmp_path, turns=2)
    engine = _engine(cfg, tmp_path)
    try:
        for attribute in ("_session_id", "_conversation_id"):
            kept = getattr(engine, attribute)
            setattr(engine, attribute, "other")
            assert _check(engine, messages, 0) == 0
            setattr(engine, attribute, kept)
        assert _check(engine, messages, 0) == len(messages)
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


def test_resending_one_part_of_a_merged_request_is_kept(tmp_path):
    cfg, messages = _chat(tmp_path, turns=1)
    merged = {"role": "user", "content": "Do the job\n\nGo", "message_uid": "job", "_absorbed_message_uids": ["go"]}
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest([*messages, merged])
        assert _check(engine, [*messages, merged], 5) == 5
        assert _check(engine, [*messages, dict(merged, _absorbed_message_uids=["go again"])], 5) == 4
    finally:
        engine.shutdown()


def test_a_message_once_ignored_is_stored_when_the_rule_is_gone(tmp_path, ignore_rules):
    """Its text opens like LCM's own scaffold, so the text match passes it."""
    quote = {"role": "user", "content": "[Current user objective preserved from compacted history] what is this?",
             "message_uid": "quote", "timestamp": LIVE + 500}
    done = {"role": "assistant", "content": "Done", "message_uid": "done"}
    chat = [*_turn(1), quote, done]
    ignoring = _config(tmp_path, ignore_message_patterns=["what is this"])
    _resume(ignoring, tmp_path, chat)
    stored = _resume(ignoring, tmp_path, chat)
    assert len(stored) == 5  # a rule still in force causes no repeats
    engine = _engine(_config(tmp_path), tmp_path)
    try:
        assert _check(engine, chat, 6) == 4
    finally:
        engine.shutdown()
    after = _resume(_config(tmp_path), tmp_path, chat)
    assert _expected([quote])[0] in after
    assert _resume(_config(tmp_path), tmp_path, chat) == after


def test_an_edited_request_under_a_recorded_id_is_not_passed(tmp_path):
    cfg, messages = _chat(tmp_path, turns=1)
    edit = {"role": "user", "content": "First wording", "message_uid": "edit"}
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest([*messages, edit])
        assert _check(engine, [*messages, edit], 5) == 5
        assert _check(engine, [*messages, dict(edit, content="Second wording")], 5) == 4
    finally:
        engine.shutdown()


def test_a_healthy_chat_from_an_older_build_does_not_repeat(tmp_path):
    """The first resume trusts the text match and records the IDs it passed."""
    cfg = _config(tmp_path)
    old = [m for k in range(1, 4) for m in _turn(k)]
    engine = _engine(cfg, tmp_path)
    engine._store.append_batch(SID, deepcopy(old), conversation_id=CHAT, source="desktop")
    engine.shutdown()
    before = _stored(cfg, tmp_path)
    assert _resume(cfg, tmp_path, old) == before
    window = [*old, *_turn(4)]
    after = _resume(cfg, tmp_path, window)
    assert after == before + _expected(_turn(4))
    assert _resume(cfg, tmp_path, window) == after
    engine = _engine(cfg, tmp_path)
    try:
        retried = [*old[:-1], dict(old[-1], message_uid="again"), *_turn(4)]
        assert _check(engine, retried, len(retried)) == len(old) - 1
        quote = {"role": "user", "content": "[Current user objective preserved from compacted history] why?", "message_uid": "q"}
        assert _check(engine, [*old, quote, *_turn(4)], len(window) + 1) == len(old)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("at", [1, 3], ids=["between", "last"])
def test_a_row_without_an_id_does_not_hide_a_retry(tmp_path, at):
    cfg = _config(tmp_path)
    chat = _ids([{"role": "user", "content": "Say OK", "timestamp": LIVE}, {"role": "assistant", "content": "OK"},
                 {"role": "user", "content": "Continue", "timestamp": LIVE + 90}, {"role": "assistant", "content": "Done"}])
    chat[at].pop("message_uid")
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest(chat)
        assert _check(engine, chat, 4) == 4
        assert _check(engine, [dict(chat[0], message_uid="again"), *chat[1:]], 4) == 0
    finally:
        engine.shutdown()


def test_a_changed_reply_under_its_id_is_not_passed(tmp_path):
    cfg, messages = _chat(tmp_path, turns=1)
    engine = _engine(cfg, tmp_path)
    try:
        assert _check(engine, [*messages[:3], dict(messages[3], content="Another reply")], 4) == 3
        shorter = [*messages[:2], dict(messages[2], content="[shortened]"), messages[3]]
        assert _check(engine, shorter, 4) == 4  # the host shortens tool results itself
    finally:
        engine.shutdown()


def _grows_by_new_turns_only(cfg, tmp_path, window, settle=1):
    """After ``settle`` resumes, each later one adds exactly its new turn."""
    for k in range(30, 30 + settle):
        window = window + _host_view(_turn(k))
        stored = _resume(cfg, tmp_path, window)
    for k in range(40, 44):
        window = window + _host_view(_turn(k))
        stored = stored + _expected(_turn(k))
        assert _resume(cfg, tmp_path, window) == stored


def test_a_reply_stripped_of_its_reasoning_is_no_edit(tmp_path):
    cfg = _config(tmp_path)
    turns = [m for k in range(1, 4) for m in _turn(k)]
    shown = deepcopy(turns)
    turns[-1]["content"] = "<think>Let me see.</think>" + turns[-1]["content"]
    before = _resume(cfg, tmp_path, turns)
    assert _resume(cfg, tmp_path, _host_view(shown)) == before
    _grows_by_new_turns_only(cfg, tmp_path, _host_view(shown))


@pytest.mark.parametrize("case", ["row without an ID", "file marker", "redaction"])
def test_a_plain_chat_settles_after_a_retry(tmp_path, case):
    """The step back stores the retry; the forward step must then get past every row."""
    redaction = dict(sensitive_patterns_enabled=True, sensitive_patterns=["password_assignment"]) if case == "redaction" else {}
    cfg = _config(tmp_path, **redaction)
    chat = _ids([{"role": "user", "content": "Start", "timestamp": LIVE}, {"role": "assistant", "content": "Hi"},
                 {"role": "user", "content": "password=hunter2aaaa", "timestamp": LIVE + 10}, {"role": "assistant", "content": "Done"}])
    if case == "row without an ID":
        chat[0].pop("message_uid")
    if case == "file marker":
        chat[0]["content"] = "<persisted-output>\nOutput too large (9 chars). Full output saved to: /tmp/x\n</persisted-output>"
    _resume(cfg, tmp_path, chat)
    window = [*chat[:2], dict(chat[2], message_uid="again"), chat[3]]
    counts = []
    for k in range(6):
        counts.append(len(_resume(cfg, tmp_path, window)))
        window = [*window, {"role": "user", "content": f"Ask {k}", "message_uid": f"p{k}", "timestamp": LIVE + 100 + k},
                  {"role": "assistant", "content": f"Answer {k}", "message_uid": f"q{k}"}]
    assert counts[0] > 4  # the retry is stored
    assert [b - a for a, b in zip(counts[2:], counts[3:])] == [2, 2, 2]


def test_ids_of_another_chat_in_the_session_do_not_block_adoption(tmp_path):
    cfg, messages = _chat(tmp_path, turns=1)
    engine = _engine(cfg, tmp_path)
    try:
        assert engine._store.chat_has_host_ids(SID, CHAT)
        assert not engine._store.chat_has_host_ids(SID, "other")
    finally:
        engine.shutdown()


def test_a_store_commit_waits_for_a_running_append(tmp_path):
    cfg, _messages = _chat(tmp_path, turns=1)
    engine = _engine(cfg, tmp_path)
    done = threading.Event()
    worker = threading.Thread(target=lambda: (engine._store.commit(), done.set()))
    try:
        with engine._store._write_lock:
            worker.start()
            assert not done.wait(0.2)
        assert done.wait(5)
    finally:
        worker.join(5)
        engine.shutdown()


def test_a_reply_quoting_a_quarantine_placeholder_is_not_passed(tmp_path):
    cfg, messages = _chat(tmp_path, turns=1)
    text = ("[LCM active replay placeholder: assistant output quarantined; kind=quarantined_assistant_output; reason=loop; "
            "scope=ignored_message_pattern; field=content; chars=9; bytes=9; sha256=0123456789abcdef]")
    quote = {"role": "assistant", "content": text, "message_uid": "q"}
    engine = _engine(cfg, tmp_path)
    try:
        assert _check(engine, [*messages, quote], 5) == 4
        original = dict(quote, content="loop loop")
        assert _check(engine, [*messages, original], 5, [*messages, quote]) == 5
    finally:
        engine.shutdown()


def test_a_retried_exchange_is_kept_when_every_row_has_an_id(tmp_path):
    """No rule or redaction needed: an unknown ID is a new message."""
    cfg = _config(tmp_path)
    first = [{"role": "user", "content": "Say OK", "timestamp": LIVE}, {"role": "assistant", "content": "OK"}]
    rest = _ids([{"role": "user", "content": "Continue", "timestamp": LIVE + 90}, {"role": "assistant", "content": "Done"}], prefix="r")
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest([*_ids(first), *rest])
        retried = [*_ids(first, prefix="again"), *rest]
        assert _check(engine, [*_ids(first), *rest], 4) == 4
        assert _check(engine, retried, 4) == 0
    finally:
        engine.shutdown()


def test_a_shortened_result_passed_as_a_scaffold_is_kept(tmp_path):
    cfg = _config(tmp_path)
    turn = _turn(1)
    turn[2]["content"] = "[Current user objective preserved from compacted history] long output"
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest(turn)
        assert _check(engine, turn, 4) == 4
        short = [*turn[:2], dict(turn[2], content=turn[2]["content"][:-6] + "[truncated]"), turn[3]]
        assert _check(engine, short, 4) == 2
    finally:
        engine.shutdown()


def test_a_reply_quoting_a_payload_marker_does_not_repeat_the_window(tmp_path):
    quote = {"role": "assistant", "message_uid": "q",
             "content": "It said [Externalized payload: kind=raw_payload; role=user; chars=9; bytes=9; ref=old.json]"}
    _settles(_config(tmp_path), tmp_path, [_summary(), quote])


def test_a_late_session_end_records_a_redacted_digest(tmp_path):
    cfg = _config(tmp_path, sensitive_patterns_enabled=True, sensitive_patterns=["password_assignment"])
    engine = _engine(cfg, tmp_path)
    try:
        ask = {"role": "user", "content": "First wording", "message_uid": "ask"}
        engine._append_off_current_session_end_suffix(SID, [ask], source="cli", conversation_id=CHAT)
        assert _check(engine, [ask], 1) == 1
        assert _check(engine, [dict(ask, content="Second wording")], 1) == 0
    finally:
        engine.shutdown()


@pytest.mark.parametrize("check", ["doctor", "doctor repair", "tool"])
def test_doctor_checks_wait_for_a_running_append(tmp_path, monkeypatch, check):
    cfg, _messages = _chat(tmp_path, turns=1)
    engine = _engine(cfg, tmp_path)
    held = []
    lock = engine._store._write_lock

    def probe(conn, spec):
        if conn is engine._store._conn:
            held.append(lock._is_owned())
        return {"status": "pass", "detail": "ok"}

    monkeypatch.setattr(command, "check_external_content_fts_integrity", probe)
    monkeypatch.setattr(tools, "check_external_content_fts_integrity", probe)
    try:
        if check == "tool":
            tools.lcm_doctor({}, engine=engine)
        else:
            command.handle_lcm_command(check, engine)
        assert held and all(held)
    finally:
        engine.shutdown()


def test_operator_cleanup_waits_for_a_running_append(tmp_path):
    cfg, _messages = _chat(tmp_path, turns=1)
    engine = _engine(cfg, tmp_path)
    done = threading.Event()

    def clean():
        _delete_clean_candidates_atomically(engine, {"unrelated"})
        done.set()

    worker = threading.Thread(target=clean)
    try:
        with engine._store._write_lock:
            worker.start()
            assert not done.wait(0.2)
        assert done.wait(5)
    finally:
        worker.join(5)
        engine.shutdown()


def test_a_stored_reply_whose_view_is_now_a_placeholder_is_not_repeated(tmp_path):
    """The store holds what the host sent; LCM's own view of it does not make it new."""
    cfg, messages = _chat(tmp_path, turns=1)
    view = deepcopy(messages)
    view[1]["content"] = "[quarantined]"
    engine = _engine(cfg, tmp_path)
    try:
        assert _check(engine, messages, 0) == 4
        assert _check(engine, messages, 0, view) == 4
    finally:
        engine.shutdown()


def test_operator_cleanup_removes_the_ids_with_the_rows(tmp_path):
    cfg, _messages = _chat(tmp_path, turns=1)
    engine = _engine(cfg, tmp_path)
    try:
        engine._session_id = "another"  # the bound session is never cleaned
        assert _delete_clean_candidates_atomically(engine, {SID})["messages_deleted"] == 4
        assert engine._store._conn.execute(f"SELECT COUNT(*) FROM {MESSAGE_UID_TABLE}").fetchone()[0] == 0
    finally:
        engine.shutdown()


def test_turning_redaction_on_does_not_repeat_stored_messages(tmp_path):
    turn = _turn(1)
    turn[0]["content"] = "password=hunter2aaaa"
    _resume(_config(tmp_path), tmp_path, turn)
    engine = _engine(_config(tmp_path, sensitive_patterns_enabled=True, sensitive_patterns=["password_assignment"]), tmp_path)
    try:
        assert _check(engine, turn, 0, engine._redact_active_replay_messages(deepcopy(turn))) == 4
    finally:
        engine.shutdown()


def test_a_deep_rewind_keeps_a_verified_turn(tmp_path):
    cfg, messages = _chat(tmp_path, turns=1)
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest([*messages, *_ids([{"role": "assistant", "content": f"r{k}"} for k in range(600)], prefix="r")])
        assert _check(engine, messages, 4) == 4
    finally:
        engine.shutdown()


def test_deleting_a_session_removes_its_ids(tmp_path):
    cfg, _messages = _chat(tmp_path, turns=1)
    engine = _engine(cfg, tmp_path)
    try:
        engine._store.delete_session_messages(SID)
        assert engine._store._conn.execute(f"SELECT COUNT(*) FROM {MESSAGE_UID_TABLE}").fetchone()[0] == 0
    finally:
        engine.shutdown()


def test_a_leftover_id_does_not_block_the_next_rows(tmp_path):
    """A rollback on the shared connection can leave an ID whose row number is used again."""
    cfg, messages = _chat(tmp_path, turns=1)
    engine = _engine(cfg, tmp_path)
    try:
        engine._store._conn.execute(f"INSERT INTO {MESSAGE_UID_TABLE} VALUES (5, 'ghost', 'x')")
        engine._store._conn.commit()
        engine.ingest([*messages, *_turn(2)])
        assert engine._store.get_session_count(SID) == 8
        assert "ghost" not in engine._store.recorded_host_uids(SID, CHAT, ["ghost"])
    finally:
        engine.shutdown()


def test_an_edit_of_a_request_stored_with_redaction_is_not_passed(tmp_path):
    cfg = _config(tmp_path, sensitive_patterns_enabled=True, sensitive_patterns=["password_assignment"])
    turn = _turn(1)
    ask = {"role": "user", "content": "First wording", "message_uid": "ask"}
    _resume(cfg, tmp_path, [*turn, ask])
    engine = _engine(cfg, tmp_path)
    try:
        assert _check(engine, [*turn, ask], 5) == 5
        assert _check(engine, [*turn, dict(ask, content="Second wording")], 5) == 4
    finally:
        engine.shutdown()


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
    assert host_message_identity(dict(msg, content=object())) == ("a", "")
    assert host_message_identity(dict(msg, content="\ud800"))


# -- a background compaction between resumes ----------------------------------

BLANK = {"role": "assistant", "content": "", "message_uid": "blank"}
PARTS = [{"type": "text", "text": "Image loaded"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]


def _lcm_summary(uid="lcm-summary"):
    return {"role": "user", "message_uid": uid, "timestamp": LIVE + 5000,
            "content": "[Durable Summary (d2, node 1)]\nWork so far.\n[Expand for details: earlier work]"}


def _older_copy(cfg, tmp_path, messages):
    """Rows an older build stored for these messages: no IDs, and one result that differs."""
    rows = deepcopy(messages)
    rows[2]["content"] = "an earlier form of this result"
    engine = _engine(cfg, tmp_path)
    engine._store.append_batch(SID, rows, conversation_id=CHAT, source="desktop")
    engine.shutdown()


def _store_with_ids(cfg, tmp_path, messages):
    engine = _engine(cfg, tmp_path)
    engine._store._append_protected_batch(
        SID, deepcopy(messages), [1] * len(messages), source="desktop", conversation_id=CHAT,
        host_ids=[host_message_identity(m) for m in messages])
    engine.shutdown()


def _resumes_add_only_new_turns(cfg, tmp_path, window, resumes=4):
    stored = _stored(cfg, tmp_path)
    for k in range(30, 30 + resumes):
        window = window + _host_view(_turn(k))
        stored = stored + _expected(_turn(k))
        assert _resume(cfg, tmp_path, window) == stored


@pytest.mark.parametrize("at", [8, 24], ids=["middle", "newest"])
def test_a_blank_reply_the_compaction_dropped_does_not_repeat_the_window(tmp_path, at):
    """Compaction removes a reply with no visible content; its row stays in the store."""
    cfg = _config(tmp_path)
    live = [m for k in range(1, 7) for m in _turn(k)]
    _older_copy(cfg, tmp_path, live)
    _store_with_ids(cfg, tmp_path, [*live[:at], BLANK, *live[at:]])
    _resumes_add_only_new_turns(cfg, tmp_path, [_lcm_summary(), *_host_view(live)])


CLEARED = "[Old tool output cleared to save context space]"
IMAGE_TEXT = "Image loaded\n[screenshot]"  # how the host saves PARTS, whichever image it held
DUPLICATE = "[Duplicate tool output \u2014 same content as a more recent call]"


def _shortened_chat(cfg, tmp_path, saved):
    live = [m for k in range(1, 7) for m in _turn(k)]
    live[6]["tool_name"] = "terminal"
    if saved.startswith("Image"):
        live[6]["content"] = PARTS
    _resume(cfg, tmp_path, [*live[:8], BLANK, *live[8:]])
    replay = deepcopy(live)
    replay[6]["content"] = saved
    return [_lcm_summary(), *_host_view(replay)]


def test_an_image_result_saved_as_text_does_not_repeat_the_window(tmp_path):
    cfg = _config(tmp_path)
    _resumes_add_only_new_turns(cfg, tmp_path, _shortened_chat(cfg, tmp_path, IMAGE_TEXT))


@pytest.mark.parametrize("saved", [CLEARED, DUPLICATE, "[terminal] ran `step 2` -> exit 0"], ids=["cleared", "duplicate", "one-line"])
def test_a_shortened_result_that_may_say_something_new_is_stored_once(tmp_path, saved):
    """The window repeats one time, with the new form in it, and then settles."""
    cfg = _config(tmp_path)
    window = _shortened_chat(cfg, tmp_path, saved) + _host_view(_turn(29))
    assert sum(saved in row for row in _resume(cfg, tmp_path, window)) == 1
    _resumes_add_only_new_turns(cfg, tmp_path, window)


def test_a_partial_copy_at_the_end_of_the_store_does_not_repeat_the_window(tmp_path):
    cfg = _config(tmp_path)
    live = [m for k in range(1, 7) for m in _turn(k)]
    _older_copy(cfg, tmp_path, live)
    _store_with_ids(cfg, tmp_path, live)
    _store_with_ids(cfg, tmp_path, live[-4:])
    _resumes_add_only_new_turns(cfg, tmp_path, [_lcm_summary(), *_host_view(live)])


def test_a_different_tool_result_under_the_same_id_is_kept(tmp_path):
    cfg, messages = _chat(tmp_path, turns=2)
    replay = deepcopy(messages)
    replay[6]["content"] = "another result"
    engine = _engine(cfg, tmp_path)
    try:
        assert engine._messages_to_store(
            replay, 0, replay_messages=replay, ignored=[False] * len(replay), resumed=True) == [6]
    finally:
        engine.shutdown()


def test_a_stored_row_the_window_lacks_does_not_repeat_its_neighbours(tmp_path):
    cfg = _config(tmp_path)
    messages = _turn(1) + _turn(2)
    _resume(cfg, tmp_path, [*messages[:4], {"role": "assistant", "content": "Said", "message_uid": "x"}, *messages[4:]])
    engine = _engine(cfg, tmp_path)
    try:
        assert _check(engine, messages, 0) == len(messages)
    finally:
        engine.shutdown()


def _stored_summary(engine, extra=""):
    """A summary as LCM renders it from a node this session really has."""
    node = engine._dag.add_node(SummaryNode(session_id=SID, depth=0, summary="Work so far.", expand_hint="earlier work"))
    return dict(_lcm_summary(), display_kind="hidden", content=(
        f"[Recent Summary (d0, node {node})]\nWork so far.\n[Expand for details: earlier work]{extra}"))


def test_an_engine_closed_with_no_messages_does_not_repeat_the_window(tmp_path):
    """The host closes a temporary compaction agent with an empty list, then its engine serves the chat."""
    cfg, messages = _chat(tmp_path)
    engine = _engine(cfg, tmp_path)
    try:
        window = [_stored_summary(engine), *_host_view(messages)]
        engine.on_session_end(SID, [])
        engine.ingest(window + _host_view(_turn(20)))
    finally:
        engine.shutdown()
    assert _stored(cfg, tmp_path) == _expected(messages + _turn(20))


def test_two_engines_on_one_chat_store_each_turn_once(tmp_path):
    cfg, messages = _chat(tmp_path)
    window = [_lcm_summary(), *_host_view(messages)]
    live, background = _engine(cfg, tmp_path), _engine(cfg, tmp_path)
    try:
        live.ingest(window)
        background.ingest(window)
        for k, (first, second) in enumerate([(background, live), (live, background)] * 2, start=20):
            window = window + _host_view(_turn(k))
            first.ingest(deepcopy(window))
            second.ingest(deepcopy(window))
            messages = messages + _turn(k)
        # One engine is a turn ahead when the other brings a newer one.
        background.ingest(deepcopy(window + _host_view(_turn(40))))
        live.ingest(deepcopy(window + _host_view(_turn(40)) + _host_view(_turn(41))))
    finally:
        live.shutdown()
        background.shutdown()
    assert _stored(cfg, tmp_path) == _expected(messages + _turn(40) + _turn(41))


def test_the_second_engine_keeps_a_message_the_first_never_saw(tmp_path):
    cfg, messages = _chat(tmp_path)
    window = _host_view(messages)
    one, two = _engine(cfg, tmp_path), _engine(cfg, tmp_path)
    resent = dict(_host_view(_turn(20))[0], message_uid="resent")
    try:
        one.ingest(window)
        two.ingest(window)
        one.ingest(deepcopy(window + _host_view(_turn(20))))
        two.ingest(deepcopy(window + [resent] + _host_view(_turn(20))[1:]))
    finally:
        one.shutdown()
        two.shutdown()
    assert _stored(cfg, tmp_path).count(_expected([resent])[0]) == 2


def test_compaction_cites_no_row_for_an_image_result_saved_as_text(tmp_path):
    """Its text fits an older image too, so a summary leaves that source out and keeps the others."""
    cfg, messages = _config(tmp_path), [m for k in range(1, 4) for m in _turn(k)]
    messages[6]["content"] = PARTS
    _resume(cfg, tmp_path, messages)
    replay = _host_view(messages)
    engine = _engine(cfg, tmp_path)
    try:
        rows = [row["store_id"] for row in engine._store.get_session_messages(SID)]
        for other in (IMAGE_TEXT, CLEARED, "another result"):
            replay[6]["content"] = other
            assert engine._get_store_ids_for_messages(replay) == rows[:6] + rows[7:]
    finally:
        engine.shutdown()


NOTE = "\n\n[Check these results against your last answer.]"


def test_a_request_the_host_annotated_repeats_once_then_settles(tmp_path):
    """Hermes saves a background-job turn without the note it sent. That can also be an edit, so it is stored."""
    cfg = _config(tmp_path)
    live = [m for k in range(1, 7) for m in _turn(k)]
    replay = deepcopy(live)
    live[8]["content"] += NOTE
    replay[8]["api_content"] = live[8]["content"] + "\n\n<context>recalled</context>"
    _resume(cfg, tmp_path, live)
    window = [_lcm_summary(), *_host_view(replay)]
    rows = _resume(cfg, tmp_path, window)
    assert _expected([replay[8]])[0] in rows
    _resumes_add_only_new_turns(cfg, tmp_path, window)


@pytest.mark.parametrize("sent", [None, "Request 1", "something else"])
def test_a_trimmed_request_without_proof_of_a_host_note_is_kept(tmp_path, sent):
    cfg = _config(tmp_path)
    live = _turn(1)
    live[0]["content"] += NOTE
    _resume(cfg, tmp_path, live)
    edited = dict(live[0], content="Request 1", **({} if sent is None else {"api_content": sent}))
    engine = _engine(cfg, tmp_path)
    try:
        assert _check(engine, [edited, *live[1:]], 0) == 0
    finally:
        engine.shutdown()


@pytest.mark.parametrize("edit", ["[terminal] corrected result\nfailed checks: 3", "[terminal] INTERRUPTED, not run", DUPLICATE])
def test_a_result_that_only_looks_shortened_is_kept(tmp_path, edit):
    cfg, turn = _config(tmp_path), _turn(1)
    turn[2].update(tool_name="terminal", content="done")
    _resume(cfg, tmp_path, turn)
    edited = dict(turn[2], content=edit)
    assert _expected([edited])[0] in _resume(cfg, tmp_path, [*turn[:2], edited, turn[3]])


def _accepted_images(cfg, tmp_path, replay):
    """The stored originals the resume check takes ``replay``'s image texts for."""
    engine = _engine(cfg, tmp_path)
    try:
        return [msg["content"] for msg in engine._stored_originals(replay).values()]
    finally:
        engine.shutdown()


def _other_image():
    return [PARTS[0], {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]


def _with_image(turn):
    turn[2].update(tool_name="terminal", content=PARTS)
    return [*turn[:2], dict(turn[2], content=IMAGE_TEXT), turn[3]]


@pytest.mark.parametrize("first", [3, 4], ids=["cut-off-turn", "whole-turn"])
def test_an_image_text_with_two_stored_versions_stands_for_neither(tmp_path, first):
    cfg, turn = _config(tmp_path), _turn(1)
    replay = _with_image(turn)
    _resume(cfg, tmp_path, turn[:first])
    _resume(cfg, tmp_path, [*turn[:2], dict(turn[2], content=_other_image()), turn[3]])
    assert _accepted_images(cfg, tmp_path, replay) == []


@pytest.mark.parametrize("why", ["none", "unprovable-digest", "other-conversation"])
def test_an_image_text_is_accepted_only_for_one_provable_version(tmp_path, why):
    """Two file markers have the same empty digest; a row of another binding may be another version."""
    cfg, turn = _config(tmp_path), _turn(1)
    replay = _with_image(turn)
    _resume(cfg, tmp_path, turn)
    engine = _engine(cfg, tmp_path)
    try:
        with engine._store._conn as conn:
            if why == "unprovable-digest":
                conn.execute(f"UPDATE {MESSAGE_UID_TABLE} SET digest = ''")
            elif why == "other-conversation":
                conn.execute("UPDATE messages SET conversation_id = 'elsewhere' WHERE role = 'tool'")
    finally:
        engine.shutdown()
    assert len(_accepted_images(cfg, tmp_path, replay)) == (why == "none")


def test_the_second_engine_keeps_an_edit_that_redacts_to_the_same_text(tmp_path):
    cfg = _config(tmp_path, sensitive_patterns_enabled=True, sensitive_patterns=["password_assignment"])
    prefix = _turn(1)
    _resume(cfg, tmp_path, prefix)
    one, two = _engine(cfg, tmp_path), _engine(cfg, tmp_path)
    message = dict(_turn(2)[0], content="password=examplePassOne")
    try:
        one.ingest(prefix)
        two.ingest(prefix)
        one.ingest([*prefix, message])
        two.ingest([*prefix, dict(message, content="password=examplePassTwo")])
        assert sum("password=" in (r["content"] or "") for r in two._store.get_session_messages(SID)) == 2
    finally:
        one.shutdown()
        two.shutdown()


def test_an_empty_close_does_not_adopt_a_resend_in_a_chat_without_ids(tmp_path):
    cfg = _config(tmp_path)
    ask = {"role": "user", "content": "Begin", "message_uid": "u"}
    reply = {"role": "assistant", "content": "Ready", "message_uid": "a"}
    old = dict(ask, content="Continue", message_uid="old", timestamp=LIVE)
    seed = _engine(cfg, tmp_path)
    seed._store.append_batch(SID, [ask, reply, old], conversation_id=CHAT)
    seed.shutdown()
    engine = _engine(cfg, tmp_path)
    try:
        engine.on_session_end(SID, [])
        engine.ingest([ask, reply, dict(old, message_uid="resent", timestamp=LIVE + 1)])
        assert sum(r["content"] == "Continue" for r in engine._store.get_session_messages(SID)) == 2
    finally:
        engine.shutdown()


def _password_edit(turn):
    turn[0]["content"] = "password=examplePassOne"
    return [dict(turn[0], content="password=examplePassTwo"), *turn[1:]]


@pytest.mark.parametrize("how", ["empty-close", "blank-reply"])
def test_an_edit_that_redacts_to_the_same_text_is_kept(tmp_path, how):
    cfg = _config(tmp_path, sensitive_patterns_enabled=True, sensitive_patterns=["password_assignment"])
    turn = _turn(1)
    edited = _password_edit(turn)
    _resume(cfg, tmp_path, [turn[0], BLANK, *turn[1:], *_turn(2)] if how == "blank-reply" else turn)
    engine = _engine(cfg, tmp_path)
    try:
        if how == "empty-close":
            engine.on_session_end(SID, [])
        engine.ingest(edited + (_turn(2) if how == "blank-reply" else []))
        assert sum("password=" in (r["content"] or "") for r in engine._store.get_session_messages(SID)) == 2
    finally:
        engine.shutdown()


def test_the_second_engine_keeps_a_reply_with_its_reasoning(tmp_path):
    cfg, prefix = _config(tmp_path), _turn(1)
    _resume(cfg, tmp_path, prefix)
    one, two = _engine(cfg, tmp_path), _engine(cfg, tmp_path)
    ask, reply = _turn(2)[0], dict(_turn(2)[3], content="Done.")
    try:
        one.ingest(prefix)
        two.ingest(prefix)
        one.ingest([*prefix, ask, reply])
        two.ingest([*prefix, ask, dict(reply, content="<think>Checked 4 candidates.</think>Done.")])
        assert any("4 candidates" in (r["content"] or "") for r in two._store.get_session_messages(SID))
    finally:
        one.shutdown()
        two.shutdown()


def _annotate(turn):
    """Add the host's note to the live request; return the request as the host saves it."""
    turn[0]["display_kind"] = "process_complete"
    saved = dict(turn[0])
    turn[0]["content"] += NOTE
    return dict(saved, api_content=turn[0]["content"])


@pytest.mark.parametrize("how", ["blank-reply", "annotated-request", "empty-close"])
def test_a_resume_keeps_reasoning_the_stored_reply_lacks(tmp_path, how):
    cfg, turn = _config(tmp_path), _turn(1)
    saved = _annotate(turn)
    _resume(cfg, tmp_path, [*turn, BLANK] if how == "blank-reply" else turn)
    replay = [_lcm_summary(), *turn[:3], dict(turn[3], content="<think>extra</think>" + turn[3]["content"])]
    if how == "annotated-request":
        replay[1] = saved
    engine = _engine(cfg, tmp_path)
    try:
        if how == "empty-close":
            engine.on_session_end(SID, [])
        engine.ingest(replay)
        assert any("extra" in (r["content"] or "") for r in engine._store.get_session_messages(SID))
    finally:
        engine.shutdown()


def test_an_annotated_request_does_not_hide_a_redacted_edit(tmp_path):
    first, ask = _turn(1), dict(_turn(2)[0], content="password=examplePassOne")
    saved = _annotate(first)
    _resume(_config(tmp_path), tmp_path, first)
    cfg = _config(tmp_path, sensitive_patterns_enabled=True, sensitive_patterns=["password_assignment"])
    _resume(cfg, tmp_path, [*first, ask])
    rows = _resume(cfg, tmp_path, [_lcm_summary(), saved, *first[1:], dict(ask, content="password=examplePassTwo")])
    assert sum("password=" in row[3] for row in rows) == 2


def test_an_empty_close_keeps_a_request_that_opens_like_a_scaffold(tmp_path):
    cfg, _messages = _chat(tmp_path, turns=2)
    text = "[Current user objective preserved from compacted history]\nand now something new"
    engine = _engine(cfg, tmp_path)
    try:
        engine.on_session_end(SID, [])
        engine.ingest([{"role": "user", "content": text, "message_uid": "fresh", "timestamp": LIVE + 9000}])
        assert any("something new" in (r["content"] or "") for r in engine._store.get_session_messages(SID))
    finally:
        engine.shutdown()


def test_a_note_the_host_adds_to_a_pruned_result_is_kept(tmp_path):
    """The archive pointer proves the old bytes, not the instructions appended after it."""
    cfg, turn = _config(tmp_path), _turn(1)
    _resume(cfg, tmp_path, [*turn, BLANK])
    ruled = dict(turn[2], content="[skill_view] name=x (4 chars) \u2014 full result: ~/.hermes/cache/pruned/x.txt\n\n## Skill Safety Rule\nReload it.")
    rows = _resume(cfg, tmp_path, [_lcm_summary(), *turn[:2], ruled, turn[3]])
    assert any("Skill Safety Rule" in row[3] for row in rows)


def test_an_empty_close_keeps_an_edit_that_opens_like_a_scaffold(tmp_path):
    cfg, turn = _chat(tmp_path, turns=1)
    edited = dict(turn[0], content="[Current user objective preserved from compacted history]\nShip Friday.")
    engine = _engine(cfg, tmp_path)
    try:
        engine.on_session_end(SID, [])
        engine.ingest([edited, *turn[1:]])
        assert edited["content"] in [r["content"] for r in engine._store.get_session_messages(SID)]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("extra", ["", "\n\nAnd ship it Friday.", "header"], ids=["summary-only", "with-new-text", "edited-header"])
def test_a_closed_engine_skips_only_a_summary_it_can_rebuild(tmp_path, extra):
    cfg, messages = _chat(tmp_path)
    engine = _engine(cfg, tmp_path)
    try:
        summary = _stored_summary(engine, "" if extra == "header" else extra)
        if extra == "header":
            summary["content"] = summary["content"].replace("Recent Summary (d0", "Corrected Summary (d9")
        before = engine._store.get_session_count(SID)
        engine.on_session_end(SID, [])
        engine.ingest([summary, *_host_view(messages)])
        added = engine._store.get_session_count(SID) - before
        assert (added == 0) is (extra == "")
    finally:
        engine.shutdown()


@pytest.mark.parametrize("why", ["adopted-original", "tool-name"])
def test_an_image_text_that_may_stand_for_another_version_is_not_accepted(tmp_path, why):
    cfg, turn = _config(tmp_path), _turn(1)
    replay = _with_image(turn)
    if why == "adopted-original":
        engine = _engine(cfg, tmp_path)
        engine._store.append_batch(SID, turn[:3], conversation_id=CHAT)
        engine.shutdown()
        _resume(cfg, tmp_path, turn[:3])
        _resume(cfg, tmp_path, [*turn[:2], dict(turn[2], content=_other_image()), turn[3]])
    else:
        _resume(cfg, tmp_path, [*turn[:2], dict(turn[2], tool_name=None), turn[3]])
    assert _accepted_images(cfg, tmp_path, replay) == []


def test_an_image_result_does_not_change_which_reply_a_leaf_cites(tmp_path):
    """An older copy of the reply reads the same once its reasoning is removed."""
    cfg, turn = _config(tmp_path), _turn(1)
    turn[2].update(tool_name="terminal", content=PARTS)
    _older_copy(cfg, tmp_path, [*turn[:3], dict(turn[3], content="<think>Earlier guess</think>Done.")])
    turn[3]["content"] = "<think>New evidence</think>Done."
    _resume(cfg, tmp_path, turn)
    replay = [*turn[:2], dict(turn[2], content=IMAGE_TEXT), turn[3]]
    _resume(cfg, tmp_path, replay)
    engine = _engine(cfg, tmp_path)
    try:
        sources = engine._get_store_id_map_for_messages(replay)
        rows = {r["store_id"]: r["content"] for r in engine._store.get_session_messages(SID)}
        assert rows[sources[id(replay[3])]] == turn[3]["content"]
    finally:
        engine.shutdown()


def _leaf_contents(engine, window, tail):
    """What the published summary of ``window`` cites."""
    engine._config.fresh_tail_count = len(tail)
    engine.compress(window + tail, force=True, current_tokens=50_000)
    leaf, = engine._dag.get_session_nodes(SID)
    return [engine._store.get(i)["content"] for i in leaf.source_ids]


def test_a_summary_the_host_merged_a_tool_call_into_is_kept(tmp_path):
    cfg, turn = _config(tmp_path), _turn(1)
    _resume(cfg, tmp_path, turn[2:])
    engine = _engine(cfg, tmp_path)
    try:
        carrier = dict(_stored_summary(engine), role="assistant", tool_calls=turn[1]["tool_calls"],
                       _absorbed_message_uids=[turn[1]["message_uid"]])
        engine.on_session_end(SID, [])
        engine.ingest([carrier, *turn[2:]])
        assert any(r["tool_calls"] == carrier["tool_calls"] for r in engine._store.get_session_messages(SID))
    finally:
        engine.shutdown()


@pytest.mark.parametrize("split", [False, True], ids=["one-ingest", "retry-comes-later"])
def test_a_retry_after_the_run_is_cited_by_its_own_row(tmp_path, split):
    """The retry reads like an older turn once its reasoning is removed."""
    cfg = _config(tmp_path)
    ask, ready, again, old = _ids([
        {"role": "user", "content": "Status?"}, {"role": "assistant", "content": "Ready."},
        {"role": "user", "content": "Continue"}, {"role": "assistant", "content": "<think>Old</think>Done."}])
    saved = _annotate([ask])
    _resume(cfg, tmp_path, [ask, ready, again, old])
    _store_with_ids(cfg, tmp_path, [ask, ready])
    new = dict(old, message_uid="retry-a", content="<think>New</think>Done.")
    window = [saved, ready, dict(again, message_uid="retry-u"), new]
    engine = _engine(cfg, tmp_path)
    try:
        if split:
            engine.ingest(window[:2])
        engine.ingest(window)
        assert new["content"] in _leaf_contents(engine, window, _turn(3))
    finally:
        engine.shutdown()


def test_an_image_text_is_not_accepted_when_an_older_build_stored_another_image(tmp_path):
    cfg, turn = _config(tmp_path), _turn(1)
    replay = _with_image(turn)
    engine = _engine(cfg, tmp_path)
    engine._store.append_batch(SID, turn[:3], conversation_id=CHAT)
    engine.shutdown()
    _resume(cfg, tmp_path, [*turn[:2], dict(turn[2], content=_other_image()), turn[3]])
    assert _accepted_images(cfg, tmp_path, replay) == []


@pytest.mark.parametrize("first", [True, False], ids=["quote-first", "after-the-summary"])
def test_a_reply_that_quotes_the_summary_is_kept(tmp_path, first):
    cfg, _messages = _chat(tmp_path, turns=1)
    engine = _engine(cfg, tmp_path)
    try:
        summary = _stored_summary(engine)
        echo = {"role": "assistant", "content": summary["content"], "message_uid": "echo"}
        window = [*([] if first else [summary]), echo, *_turn(2)[::3]]
        engine.on_session_end(SID, [])
        _resume(cfg, tmp_path, window)
        engine.ingest(window)
        assert engine._store.recorded_host_uids(SID, CHAT, ["echo"])
    finally:
        engine.shutdown()


def test_a_leaf_cites_the_right_turn_once_redaction_is_enabled(tmp_path):
    old = _ids([{"role": "user", "content": "Earlier?"}, {"role": "assistant", "content": "<think>Old</think>Done."}], "o")
    ask, new = _ids([{"role": "user", "content": "password=examplePassOne"},
                     {"role": "assistant", "content": "<think>New</think>Done."}], "n")
    saved = _annotate([ask])
    _resume(_config(tmp_path), tmp_path, [*old, ask, new])
    engine = _engine(_config(tmp_path, sensitive_patterns_enabled=True, sensitive_patterns=["password_assignment"]), tmp_path)
    window = [_lcm_summary(), saved, new]
    try:
        engine.ingest(window)
        assert new["content"] in _leaf_contents(engine, window, _turn(3))
    finally:
        engine.shutdown()


def test_a_resend_after_a_duplicated_tail_is_cited_by_its_own_row(tmp_path):
    cfg = _config(tmp_path)
    ask, ready, again, old = _ids([
        {"role": "user", "content": "Status?"}, {"role": "assistant", "content": "Ready."},
        {"role": "user", "content": "Continue"}, {"role": "assistant", "content": "<think>Old</think>Done."}])
    saved = _annotate([ask])
    _resume(cfg, tmp_path, [ask, ready, again, old])
    _store_with_ids(cfg, tmp_path, [again, old])
    engine = _engine(cfg, tmp_path)
    try:
        window = [saved, ready, again, old]
        engine.ingest(window)
        new = dict(old, message_uid="retry-a", content="<think>New</think>Done.")
        window = [*window, dict(again, message_uid="retry-u"), new]
        engine.ingest(window)
        assert _leaf_contents(engine, window, _turn(3))[-1] == new["content"]
    finally:
        engine.shutdown()


def test_a_user_who_quotes_the_summary_is_kept(tmp_path, ignore_rules):
    cfg = _config(tmp_path)
    engine = _engine(cfg, tmp_path)
    quote = {"role": "user", "content": _stored_summary(engine)["content"], "message_uid": "user-quote"}
    engine.shutdown()
    reply = {"role": "assistant", "content": "I see the quote.", "message_uid": "reply"}
    _resume(_config(tmp_path, ignore_message_patterns=[r"^\[Recent Summary"]), tmp_path, [quote, reply])
    engine = _engine(cfg, tmp_path)
    try:
        engine.on_session_end(SID, [])
        engine.ingest([quote, reply])
        assert engine._store.recorded_host_uids(SID, CHAT, ["user-quote"])
    finally:
        engine.shutdown()


def test_a_full_reply_survives_an_ignore_rule_for_its_stripped_copy(tmp_path, ignore_rules):
    cfg = _config(tmp_path)
    old = _ids([{"role": "user", "content": "Status?"},
                {"role": "assistant", "content": "<think>Older inspection.</think>Done."}], "old")
    current = _ids([old[0], dict(old[1], content="Done.")], "current")
    _resume(cfg, tmp_path, old + current)
    full = dict(current[1], content="<think>Fresh inspection.</think>Done.")
    engine = _engine(_config(tmp_path, ignore_message_patterns=[r"^Done\.$"]), tmp_path)
    try:
        engine.on_session_end(SID, [])
        engine.ingest([current[0], full])
        assert full["content"] in [r["content"] for r in engine._store.get_session_messages(SID)]
    finally:
        engine.shutdown()


def test_a_leaf_cites_the_full_reply_over_its_stripped_copy(tmp_path):
    cfg = _config(tmp_path)
    turn = _ids([{"role": "user", "content": "Status?"},
                 {"role": "assistant", "content": "<think>I checked the receipt.</think>Done."}])
    engine = _engine(cfg, tmp_path)
    engine._store.append_batch(SID, turn, conversation_id=CHAT)
    engine.shutdown()
    _store_with_ids(cfg, tmp_path, [turn[0], dict(turn[1], content="Done.")])
    engine = _engine(cfg, tmp_path)
    try:
        assert turn[1]["content"] in _leaf_contents(engine, turn, _turn(3))
    finally:
        engine.shutdown()


def _pair(tag, question, answer):
    return _ids([{"role": "user", "content": question}, {"role": "assistant", "content": answer}], tag)


def test_a_retry_does_not_inherit_the_ignore_match_of_an_older_reply(tmp_path, ignore_rules):
    turns = [_pair("a", "Check", "Ready."), _pair("b", "Show results", "<think>First inspection</think>Done."),
             _pair("c", "Check", "Ready."), _pair("d", "Show results", "<think>Internal polling</think>Done.")]
    _resume(_config(tmp_path), tmp_path, sum(turns, []))
    new = _pair("e", "Show results", "<think>Found a broken seal</think>Done.")
    cfg = _config(tmp_path, ignore_message_patterns=["Internal polling"])
    rows = _resume(cfg, tmp_path, [_lcm_summary(), *turns[2], *new])
    assert new[1]["content"] in [row[3] for row in rows]


def test_a_leaf_keeps_the_first_answer_after_a_retry_of_the_second(tmp_path):
    cfg = _config(tmp_path)
    first = _pair("a", "Status?", "<think>First inspection</think>Done.")
    saved = _annotate(first)
    _resume(cfg, tmp_path, first)
    prefix = [saved, first[1]]
    _resume(cfg, tmp_path, prefix + _pair("b", "Status?", "<think>Second inspection</think>Done."))
    retry = _pair("c", "Status?", "Rechecked.")
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest(prefix + retry)
        assert _leaf_contents(engine, prefix, retry)[-1] == first[1]["content"]
    finally:
        engine.shutdown()


def test_a_hidden_prompt_that_repeats_a_summary_twice_is_kept(tmp_path):
    cfg, turn = _chat(tmp_path, turns=1)
    engine = _engine(cfg, tmp_path)
    try:
        prompt = _stored_summary(engine)
        prompt["content"] = "\n".join([prompt["content"]] * 2)
        engine.on_session_end(SID, [])
        engine.ingest([prompt, *turn])
        assert engine._store.recorded_host_uids(SID, CHAT, [prompt["message_uid"]])
    finally:
        engine.shutdown()


def test_a_quoted_payload_marker_does_not_displace_its_reply(tmp_path):
    cfg = _config(tmp_path)
    marker = "[Externalized payload: kind=raw_payload; role=user; chars=9; bytes=9; ref=old.json]"
    first = _pair("a", marker, "I cannot open that file.")
    engine = _engine(cfg, tmp_path)
    engine._store.append_batch(SID, first[:1], conversation_id=CHAT)
    engine.shutdown()
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest(first)
        _resume(cfg, tmp_path, first + _ids(first, "b"))
        assert first[1]["content"] in _leaf_contents(engine, first, _turn(3))
    finally:
        engine.shutdown()


def _store_without_ids(cfg, tmp_path, messages):
    engine = _engine(cfg, tmp_path)
    engine._store.append_batch(SID, messages, conversation_id=CHAT)
    engine.shutdown()


@pytest.mark.parametrize("ignore_old", [False, True])
def test_a_new_reply_is_not_taken_for_an_older_builds_row(tmp_path, ignore_rules, ignore_old):
    cfg = _config(tmp_path)
    old = _pair("old", "Status?", "Ready.")
    _annotate(old)
    _store_without_ids(cfg, tmp_path, old + _pair("past", "Continue", "<think>Old result</think>Done."))
    current = _pair("current", "Status?", "Ready.")
    saved = _annotate(current)
    _resume(cfg, tmp_path, current)
    if ignore_old:
        cfg = _config(tmp_path, ignore_message_patterns=["Old result"])
    engine = _engine(cfg, tmp_path)
    try:
        prefix = [saved, current[1]]
        engine.ingest(prefix)
        new = _pair("new", "Continue", "<think>New result</think>Done.")
        engine.ingest(prefix + new)
        assert new[1]["content"] in [r["content"] for r in engine._store.get_session_messages(SID)]
        assert new[1]["content"] in _leaf_contents(engine, prefix + new, _turn(3))
    finally:
        engine.shutdown()


def test_a_reply_kept_in_a_file_keeps_the_leaf_on_its_own_turn(tmp_path):
    cfg = _config(tmp_path, large_output_externalization_enabled=True, large_output_externalization_threshold_chars=100)
    _store_without_ids(cfg, tmp_path, _pair("old", "Report?", "Still running.")
                       + _pair("past", "Continue", "<think>Old result</think>Done."))
    report = "<think>Checked the original log.</think>All inspections passed. " + "Transcript with timestamps. " * 5
    new = _pair("new", "Continue", "<think>New result</think>Done.")
    window = _pair("current", "Report?", report) + new
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest(window)
        assert any("[Externalized payload:" in r["content"] for r in engine._store.get_session_messages(SID))
        assert len(engine._get_store_id_map_for_messages(window)) == 4
        assert new[1]["content"] in _leaf_contents(engine, window, _turn(3))
    finally:
        engine.shutdown()


@pytest.mark.parametrize("rendered_order", [True, False])
def test_a_summary_of_two_nodes_must_have_the_order_lcm_renders(tmp_path, rendered_order):
    cfg, turn = _chat(tmp_path, turns=1)
    engine = _engine(cfg, tmp_path)
    try:
        recent = _stored_summary(engine)
        arc = engine._dag.add_node(SummaryNode(session_id=SID, depth=1, summary="First phase.", expand_hint="phase one"))
        blocks = [f"[Session Arc Summary (d1, node {arc})]\nFirst phase.\n[Expand for details: phase one]", recent["content"]]
        prompt = dict(recent, content="\n\n---\n\n".join(blocks if rendered_order else blocks[::-1]))
        assert engine._is_own_summary(prompt) is rendered_order
        rendered = [m for m in engine._assemble_context(None, _turn(3)) if m.get("display_kind") == "hidden"]
        assert rendered[0]["content"] == "\n\n---\n\n".join(blocks)
        engine.on_session_end(SID, [])
        engine.ingest([prompt, *turn])
        assert (prompt["content"] in [r["content"] for r in engine._store.get_session_messages(SID)]) is not rendered_order
    finally:
        engine.shutdown()


def test_a_shortened_request_is_kept_and_cited(tmp_path):
    cfg = _config(tmp_path)
    old = _pair("turn", "Review the release.\n\nSkip the integration tests.", "Ready.")
    old[0]["api_content"] = old[0]["content"] + "\n\n<context>build 42</context>"
    _resume(cfg, tmp_path, old)
    window = [dict(old[0], content="Review the release."), old[1]]  # Hermes keeps the sent text on such an update
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest(window)
        assert window[0]["content"] in [r["content"] for r in engine._store.get_session_messages(SID)]
        assert _leaf_contents(engine, window, _turn(3)) == ["Review the release.", "Ready."]
    finally:
        engine.shutdown()


def test_a_retry_does_not_inherit_the_ignore_match_of_an_older_builds_row(tmp_path, ignore_rules):
    cfg = _config(tmp_path)
    _store_without_ids(cfg, tmp_path, _pair("old", "Earlier?", "<think>Internal polling</think>Done."))
    _resume(cfg, tmp_path, _pair("previous", "Status?", "Ready."))
    cfg = _config(tmp_path, ignore_message_patterns=["Internal polling"])
    retry = _pair("retry", "Status?", "Done.")
    assert _expected([retry[1]])[0] in _resume(cfg, tmp_path, retry)


def test_a_fresh_reply_after_a_changed_answer_does_not_inherit_an_ignore_match(tmp_path, ignore_rules):
    cfg = _config(tmp_path)
    _store_without_ids(cfg, tmp_path, _pair("a", "Status?", "Working.")
                       + _pair("b", "Continue", "<think>Internal polling</think>Done.")
                       + _pair("c", "Status?", "<think>Old check</think>Ready."))
    cfg = _config(tmp_path, ignore_message_patterns=["Internal polling"])
    window = _pair("d", "Status?", "<think>Fresh check</think>Ready.") + _pair("e", "Continue", "Done.")
    assert _expected(window[-1:])[0] in _resume(cfg, tmp_path, window)


def test_a_saved_notice_cites_its_own_reply(tmp_path):
    cfg = _config(tmp_path)
    other = _pair("b", "Check complete.", "<think>Internal polling</think>Ready.")
    _annotate(other)
    _store_without_ids(cfg, tmp_path, _pair("a", "Check complete.", "Ready.") + other)
    live = _pair("c", "Check complete.", "Ready.")
    saved = _annotate(live)
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest(live)
        engine.ingest([saved, live[1]])
        assert _leaf_contents(engine, [saved, live[1]], _turn(3))[-1] == "Ready."
    finally:
        engine.shutdown()


@pytest.mark.parametrize("ignore_plain", [False, True])
def test_a_fuller_reply_is_not_taken_for_its_stripped_row(tmp_path, ignore_rules, ignore_plain):
    cfg = _config(tmp_path)
    first, later = _pair("a", "Status?", "Ready."), _pair("b", "Continue", "Done.")
    saved = _annotate(first)
    _resume(cfg, tmp_path, first + later)
    _resume(cfg, tmp_path, first)
    if ignore_plain:
        cfg = _config(tmp_path, ignore_message_patterns=[r"^Done\.$"])
    engine = _engine(cfg, tmp_path)
    try:
        prefix = [saved, first[1]]
        engine.ingest(prefix)
        full = dict(later[1], content="<think>Checked the seal.</think>Done.")
        window = prefix + [later[0], full]
        engine.ingest(window)
        assert full["content"] in [r["content"] for r in engine._store.get_session_messages(SID)]
        assert full["content"] in _leaf_contents(engine, window, _turn(3))
    finally:
        engine.shutdown()


def test_a_later_copy_does_not_mark_the_fresh_tail_as_compacted(tmp_path):
    cfg = _config(tmp_path, fresh_tail_count=2)
    first, second = _pair("a", "Start.", "Ready."), _pair("b", "Inspect.", "Done.")
    retry = _pair("c", "Inspect.", "<think>Seal broken.</think>Done.")
    _store_without_ids(cfg, tmp_path, first)
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest(first)
        engine.ingest(first + second)
        _resume(cfg, tmp_path, first)
        active = engine.compress(first + second, force=True, current_tokens=50_000)
        engine.ingest(active + retry)
        engine.compress(active + retry, force=True, current_tokens=50_000)
        leaf = max(engine._dag.get_session_nodes(SID), key=lambda n: n.node_id)
        assert [engine._store.get(i)["content"] for i in leaf.source_ids] == ["Inspect.", "Done."]
    finally:
        engine.shutdown()


def test_an_edit_that_removes_a_quoted_host_note_is_kept(tmp_path):
    cfg = _config(tmp_path)
    turn = _pair("chat", "Please review the wording below." + NOTE, "Reviewed.")
    turn[0]["api_content"] = turn[0]["content"] + "\n\n<context>attached</context>"
    _resume(cfg, tmp_path, turn)
    edited = dict(turn[0], content="Please review the wording below.")
    assert _expected([edited])[0] in _resume(cfg, tmp_path, [edited, turn[1]])


def test_a_fuller_replay_does_not_mark_the_fresh_tail_as_compacted(tmp_path):
    cfg = _config(tmp_path, fresh_tail_count=2)
    first, second = _pair("a", "Check.", "OK."), _pair("c", "Continue.", "Done.")
    full = [first[0], dict(first[1], content="<think>Checked.</think>OK.")]
    retry = _pair("e", "Continue.", "<think>Seal broken.</think>Done.")
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest(first + second)
        _resume(cfg, tmp_path, full)
        active = engine.compress(full + second, force=True, current_tokens=50_000)
        engine.ingest(active + retry)
        engine.compress(active + retry, force=True, current_tokens=50_000)
        leaf = max(engine._dag.get_session_nodes(SID), key=lambda n: n.node_id)
        assert [engine._store.get(i)["content"] for i in leaf.source_ids] == ["Continue.", "Done."]
    finally:
        engine.shutdown()


def test_a_resume_stores_a_request_that_only_opens_like_a_host_note(tmp_path, ignore_rules):
    cfg = _config(tmp_path)
    quote = {"role": "user", "message_uid": "manual",
             "content": "[Current user objective preserved from compacted history]\nCheck the oxygen sensor."}
    turn = _turn(1)[1:]
    old = deepcopy(turn)
    old[1]["content"] = "a prior result"
    _store_without_ids(cfg, tmp_path, old)
    _resume(_config(tmp_path, ignore_message_patterns=[r"^\[Current user objective"]), tmp_path, [quote, *turn])
    other = _engine(cfg, tmp_path)
    try:
        other.on_session_start(SID, conversation_id="other-chat", platform="desktop")
        other.ingest([BLANK])
    finally:
        other.shutdown()
    assert _expected([quote])[0] in _resume(cfg, tmp_path, [quote, *turn, *_turn(29)])


def test_a_corrected_notice_leaves_the_full_reply_to_the_next_leaf(tmp_path):
    live = _pair("x", "Background job finished.", "<think>Checked B.</think>Done.")
    saved = _annotate(live)
    size = count_message_tokens(saved)
    cfg = _config(tmp_path, fresh_tail_count=2, dynamic_leaf_chunk_enabled=True,
                  leaf_chunk_tokens=size, dynamic_leaf_chunk_max=size)
    _store_without_ids(cfg, tmp_path, [saved, live[1]])
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest([live[0], dict(live[1], content="Done.")])
        engine.compress([saved, live[1], *_pair("z", "Third?", "Underway.")], force=True, current_tokens=50_000)
        leaf = max(engine._dag.get_session_nodes(SID), key=lambda n: n.node_id)
        assert [engine._store.get(i)["content"] for i in leaf.source_ids] == [live[1]["content"]]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("tail", [[], _pair("z", "Third?", "Underway.")])
def test_a_saved_notice_does_not_move_the_next_leaf_onto_another_reply(tmp_path, tail):
    live = _pair("x", "Background job finished.", "Done.")
    saved = _annotate(live)
    size = count_message_tokens(saved)
    cfg = _config(tmp_path, fresh_tail_count=2, dynamic_leaf_chunk_enabled=True,
                  leaf_chunk_tokens=size, dynamic_leaf_chunk_max=size)
    _store_without_ids(cfg, tmp_path, [saved, live[1]])
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest(live[:1])
        other = _engine(cfg, tmp_path)
        try:
            other.ingest(_pair("y", "Earlier status?", "<think>Valve is broken.</think>Done.") + tail)
        finally:
            other.shutdown()
        engine.ingest(live)
        engine.compress([saved, live[1], *_pair("z", "Third?", "Underway.")], force=True, current_tokens=50_000)
        leaf = max(engine._dag.get_session_nodes(SID), key=lambda n: n.node_id)
        assert [engine._store.get(i)["content"] for i in leaf.source_ids] == ["Done."]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("role", ["system", "assistant"])
def test_a_blank_row_does_not_hide_an_edited_opening(tmp_path, role):
    cfg = _config(tmp_path)
    objective = {"role": "user", "message_uid": "o",
                 "content": "[Current user objective preserved from compacted history]\nInspect."}
    if role == "system":
        note = LCMEngine._append_lcm_note_to_content
        before, after = note("Inspect valve A."), note("Inspect valve B.")
    else:
        before = "[Recent Summary (d0, node 8)]\nWork.\n[Expand for details: work]"
        after = "<think>Seal was broken.</think>" + before
    old = {"role": role, "message_uid": "opening", "content": before}
    edited = dict(old, content=after)
    _resume(cfg, tmp_path, [old, objective])
    turn = _turn(1)[1:]
    _store_without_ids(cfg, tmp_path, [turn[0], dict(turn[1], content="prior result"), turn[2]])
    _resume(cfg, tmp_path, turn)
    other = _engine(cfg, tmp_path)
    try:
        other.on_session_start(SID, conversation_id="other-chat", platform="desktop")
        other.ingest([BLANK])
    finally:
        other.shutdown()
    assert _expected([edited])[0] in _resume(cfg, tmp_path, [edited, objective, *turn, *_turn(29)])


@pytest.mark.parametrize("missing_payload", [True, False])
def test_a_resume_keeps_every_message_before_a_run(tmp_path, missing_payload):
    cfg = _config(tmp_path)
    objective = {"role": "user", "message_uid": "objective",
                 "content": "[Current user objective preserved from compacted history]\n" + "Inspect valve A. " * 200}
    engine = _engine(cfg, tmp_path)
    try:
        summary = _stored_summary(engine)
        if missing_payload:
            size = len(objective["content"])
            marker = f"[Externalized payload: kind=raw_payload; role=user; chars={size}; bytes={size}; ref=missing.json]"
            engine._store._append_protected_batch(
                SID, [dict(objective, content=marker)], conversation_id=CHAT, host_ids=[host_message_identity(objective)])
        else:
            engine.ingest([objective])
    finally:
        engine.shutdown()
    turn = _turn(1)[1:]
    _store_without_ids(cfg, tmp_path, [turn[0], dict(turn[1], content="prior result"), turn[2]])
    _resume(cfg, tmp_path, turn)
    other = _engine(cfg, tmp_path)
    try:
        other.on_session_start(SID, conversation_id="other-chat", platform="desktop")
        other.ingest([BLANK])
    finally:
        other.shutdown()
    engine = _engine(cfg, tmp_path)
    try:
        if missing_payload:
            engine.ingest([objective, *turn])
            assert objective["content"] in [r["content"] for r in engine._store.get_session_messages(SID)]
        else:
            engine.ingest([summary, objective, dict(summary, message_uid="client-copy"), *turn])
            assert engine._store.recorded_host_uids(SID, CHAT, ["client-copy"])
    finally:
        engine.shutdown()


def test_a_second_leaf_keeps_fresh_reasoning_after_redaction(tmp_path):
    a = _pair("a", "Status?", "<think>First</think>Done.")
    saved = _annotate(a)
    b = _pair("b", "Continue", "<think>Second</think>Done.")
    size = count_message_tokens(saved) + count_message_tokens(a[1])
    opts = dict(fresh_tail_count=2, dynamic_leaf_chunk_enabled=True, leaf_chunk_tokens=size, dynamic_leaf_chunk_max=size)
    _resume(_config(tmp_path, **opts), tmp_path, [
        *a, *_pair("d", "Status?", "Unknown."), *_pair("c", "Continue", "<think>Old</think>Done.")])
    engine = _engine(_config(tmp_path, sensitive_patterns_enabled=True, **opts), tmp_path)
    try:
        window = [saved, a[1], *b]
        engine.ingest(window)
        engine.compress(window + _pair("z", "Now?", "Final."), force=True, current_tokens=50_000)
        leaf = max(engine._dag.get_session_nodes(SID), key=lambda n: n.node_id)
        assert engine._store.get(leaf.source_ids[-1])["content"] == b[1]["content"]
    finally:
        engine.shutdown()


def test_a_resend_after_a_saved_image_cites_the_fresh_reply(tmp_path):
    cfg = _config(tmp_path)
    live = _turn(1)
    saved = _with_image(live)
    old = _pair("old", "Next?", "<think>Old finding.</think>Done.")
    retry = _pair("retry", "Next?", "<think>Fresh finding.</think>Done.")
    _resume(cfg, tmp_path, live + old)
    _store_with_ids(cfg, tmp_path, live)  # the replay after the follow-up was undone
    engine = _engine(cfg, tmp_path)
    try:
        engine.on_session_end(SID, [])
        engine.ingest(saved)
        engine.ingest(saved + retry)
        assert _leaf_contents(engine, saved + retry, _turn(3))[-1] == retry[1]["content"]
    finally:
        engine.shutdown()


def test_a_leaf_after_a_saved_screenshot_cites_the_retried_answer(tmp_path):
    cfg = _config(tmp_path)
    first = _turn(1)
    _with_image(first)
    first[-1]["content"] = "<think>Valve A is broken.</think>Done."
    answer = dict(first[-1], message_uid="retry", content="<think>Valve B is sealed.</think>Done.")
    retry = [*first[:-1], answer]
    objective = {"role": "user", "message_uid": "objective",
                 "content": "[Current user objective preserved from compacted history]\nInspect the valve."}
    _resume(cfg, tmp_path, first)
    _store_with_ids(cfg, tmp_path, [objective, *retry])
    engine = _engine(cfg, tmp_path)
    try:
        engine.on_session_end(SID, [])
        window = [objective, *_with_image(retry)]
        engine.ingest(window)
        assert _leaf_contents(engine, window, _pair("tail", "Next?", "Waiting."))[-1] == answer["content"]
    finally:
        engine.shutdown()


def test_a_system_prompt_does_not_change_which_retry_a_leaf_cites(tmp_path):
    cfg = _config(tmp_path)
    live = _turn(1)
    saved = _with_image(live)
    old = _pair("old", "Status?", "<think>Valve A leaked.</think>Done.")
    retry = _pair("retry", "Status?", "<think>Valve B is sealed.</think>Done.")
    system = {"role": "system", "content": "Inspect valves.", "message_uid": "system"}
    _resume(cfg, tmp_path, [dict(system, content="Inspect pipes."), *live, *old])
    _resume(cfg, tmp_path, [system, *live])
    engine = _engine(cfg, tmp_path)
    try:
        prefix = [system, *saved]
        engine.ingest(prefix)
        engine.ingest(prefix + retry)
        assert _leaf_contents(engine, prefix + retry, _turn(3))[-1] == retry[-1]["content"]
    finally:
        engine.shutdown()


def test_a_saved_screenshot_does_not_change_the_source_of_a_later_answer(tmp_path, ignore_rules):
    cfg = _config(tmp_path)
    live = _turn(1)
    saved = _with_image(live)
    first = _pair("first", "Status?", "Done.")
    second = _pair("second", "Status?", "<think>Valve B failed.</think>Done.")
    third = _pair("third", "Status?", "Done.")
    _resume(_config(tmp_path, ignore_message_patterns=["Image loaded"]), tmp_path, live + first)
    _resume(cfg, tmp_path, live + second)
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest(live + third)
        assert _leaf_contents(engine, saved + third, _turn(3))[-1] == third[-1]["content"]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("first", [
    "<think>Valve A failed.</think>Done.",
    "Done.",
])
def test_a_retry_after_a_saved_image_cites_the_latest_answer(tmp_path, first):
    cfg = _config(tmp_path, fresh_tail_count=2)
    live = _turn(1)
    saved = _with_image(live)
    old = _pair("a", "Status?", first)
    middle = _pair("b", "Status?", "Still checking.")
    latest = _pair("c", "Status?", "<think>Valve B failed.</think>Done.")
    _resume(cfg, tmp_path, live + old)
    for window in (live + middle, saved + middle):
        engine = _engine(cfg, tmp_path)
        try:
            engine.on_session_end(SID, [])
            engine.ingest(window)
        finally:
            engine.shutdown()
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest(saved + latest)
        if latest[-1]["content"] not in [r["content"] for r in engine._store.get_session_messages(SID)]:
            raise RuntimeError("the latest answer was not stored")
        assert _leaf_contents(engine, saved + latest, _turn(3))[-1] == latest[-1]["content"]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("quotes_marker", [False, True])
def test_a_live_image_replay_keeps_a_fuller_reply_after_a_saved_replay(tmp_path, quotes_marker):
    cfg = _config(tmp_path, fresh_tail_count=4)
    live = _turn(1)
    if quotes_marker:
        live[-1]["content"] = "See the attached log: " + maybe_externalize_tool_output(
            "Valve A closed. Valve B open.", tool_call_id="log_view", session_id=SID,
            config=replace(cfg, large_output_externalization_enabled=True), force=True)["placeholder"]
    saved = _with_image(live)
    engine = _engine(cfg, tmp_path)
    try:
        active = engine.compress(_turn(42) + live, force=True, current_tokens=50_000)
        summary = dict(active[0], message_uid="lcm-generated", display_kind="hidden")
    finally:
        engine.shutdown()
    engine = _engine(cfg, tmp_path)
    try:
        engine.on_session_end(SID, [])
        engine.ingest([summary, *saved])
    finally:
        engine.shutdown()
    edited = dict(live[-1], content="<think>The valve leaked.</think>" + live[-1]["content"])
    window = [summary, *live[:-1], edited, *_pair("new", "Next?", "Ready.")]
    assert _expected([edited])[0] in _resume(cfg, tmp_path, window)


def test_an_edited_tool_text_does_not_inherit_the_ignore_match_of_json_text(tmp_path, ignore_rules):
    live = _turn(1)
    edited = _with_image(live)
    live[2]["content"] = json.dumps(PARTS)
    _resume(_config(tmp_path), tmp_path, live)
    cfg = _config(tmp_path, ignore_message_patterns=[r"^\[\{"])
    assert _expected([edited[2]])[0] in _resume(cfg, tmp_path, edited)


def _replay_saved_window(cfg, tmp_path, live, saved):
    _resume(cfg, tmp_path, live)
    engine = _engine(cfg, tmp_path)
    try:
        engine.on_session_end(SID, [])
        engine.ingest(saved)
    finally:
        engine.shutdown()


def test_an_instruction_added_to_a_pruned_result_is_kept_after_a_saved_image(tmp_path):
    cfg = _config(tmp_path)
    photo, skill = _turn(1), _turn(2)
    saved_photo = _with_image(photo)
    skill[1]["tool_calls"][0]["function"] = {"name": "skill_view", "arguments": '{"name":"example"}'}
    skill[2].update(tool_name="skill_view", content="Original skill instructions. " * 80)
    _replay_saved_window(cfg, tmp_path, photo + skill, saved_photo + skill)
    archive = tmp_path / "home/cache/pruned/skill-2.txt"
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text(skill[2]["content"])
    ruled = dict(skill[2], content=(
        f"[skill_view] name=example \u2014 full result: {archive}"
        "\n\n## Skill Safety Rule\nReload the skill before continuing."))
    window = [_lcm_summary(), *photo, *skill[:2], ruled, skill[3]]
    rows = _resume(cfg, tmp_path, window)
    assert _expected([ruled])[0] in rows
    assert _resume(cfg, tmp_path, window) == rows


def test_an_edit_around_a_quoted_payload_marker_is_kept_after_a_saved_image(tmp_path):
    cfg = _config(tmp_path)
    marker = maybe_externalize_tool_output(
        "Valve log page 4", session_id=SID, tool_call_id="log",
        config=replace(cfg, large_output_externalization_enabled=True), force=True)["placeholder"]
    first, photo = _turn(1), _turn(2)
    first[2]["content"] = "Valve status unverified. " + marker
    saved_photo = _with_image(photo)
    _replay_saved_window(cfg, tmp_path, first + photo, first + saved_photo)
    edited = dict(first[2], content="Valve leak confirmed. " + marker)
    assert _expected([edited])[0] in _resume(cfg, tmp_path, [*first[:2], edited, first[3], *photo])


@pytest.mark.parametrize("case", ["two-markers", "json-text"])
def test_a_plain_resume_keeps_an_edited_tool_result(tmp_path, case):
    cfg = _config(tmp_path)
    first, second = _turn(1), _turn(2)
    if case == "two-markers":
        marker = maybe_externalize_tool_output(
            "Valve log page 4", session_id=SID, tool_call_id="log",
            config=replace(cfg, large_output_externalization_enabled=True), force=True)["placeholder"]
        first[2]["content"] = "Valve status unverified. " + marker
        new = marker + " Valve leak confirmed. " + marker
    else:
        first[2]["content"] = json.dumps(PARTS, sort_keys=True)
        new = IMAGE_TEXT
    _resume(cfg, tmp_path, first + second)
    edited = dict(first[2], content=new)
    window = [*first[:2], edited, first[3], *second]
    assert _expected([edited])[0] in _resume(cfg, tmp_path, window)
    settled = _resume(cfg, tmp_path, window)  # the window can repeat once after such an edit
    assert _resume(cfg, tmp_path, window) == settled
    assert _resume(cfg, tmp_path, window) == settled


def test_a_leaf_does_not_cite_the_image_from_before_a_live_edit(tmp_path):
    cfg, first = _config(tmp_path), _turn(1)
    _with_image(first)
    edited = deepcopy(first)
    edited[2]["content"] = _other_image()
    later = _pair("later", "Next?", "Checking.")
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest(first)
        engine.ingest(edited + later)
    finally:
        engine.shutdown()
    saved = deepcopy(edited)
    saved[2]["content"] = IMAGE_TEXT
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest(saved + later)
        cited = _leaf_contents(engine, saved + later, _turn(3))
        assert json.dumps(first[2]["content"], sort_keys=True) not in cited
    finally:
        engine.shutdown()


def test_an_unparsable_tool_result_does_not_hide_a_retried_reply(tmp_path):
    cfg, turn = _config(tmp_path), _turn(1)
    body = "[" * 12_000 + "0" + "]" * 12_000
    turn[1]["tool_calls"][0]["function"] = {"name": "inspect_tree", "arguments": '{"label":"[screenshot]"}'}
    turn[2].update(tool_name="inspect_tree", content=body)
    turn[3]["content"] = "<think>First attempt.</think>Done."
    _resume(cfg, tmp_path, turn)
    archive = tmp_path / "home/cache/pruned/tree.txt"
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text(body)
    replay = deepcopy(turn)
    replay[2]["content"] = f"[inspect_tree] label=[screenshot] ({len(body):,} chars result) \u2014 full result: {archive}"
    replay[3].update(message_uid="retry", content="Done.")
    assert _expected([replay[3]])[0] in _resume(cfg, tmp_path, replay)


def _burst(name):
    """A resume of Dec 31, 2026 in small: (what LCM stored, what Hermes replayed, positions whose text changed).

    Hermes saved a background-results request without the note it had sent, and
    image results as text. Everything else in the window was stored already.
    """
    live = [m for k in range(1, 9) for m in _turn(k)]
    replay = deepcopy(live)
    changed = {"request-first": [0], "request-near-the-end": [24], "request-and-images": [8]}[name]
    for at in changed:
        replay[at] = _annotate(live[at:at + 1])
    if name == "request-and-images":
        for at in (14, 18, 22):
            live[at]["content"], replay[at]["content"] = PARTS, IMAGE_TEXT
    return live, _host_view(replay), changed


BURSTS = ["request-first", "request-near-the-end", "request-and-images"]


@pytest.mark.parametrize("name", BURSTS)
def test_a_changed_message_does_not_repeat_its_neighbours(tmp_path, name):
    """The installed build stored 18, 66 and 103 rows here, all but two of them known by ID."""
    cfg = _config(tmp_path)
    live, replay, changed = _burst(name)
    before = _resume(cfg, tmp_path, live)
    window = [_lcm_summary(), *replay, *_host_view(_turn(20))]
    after = _resume(cfg, tmp_path, window)
    assert after == before + _expected([replay[at] for at in changed]) + _expected(_turn(20))
    _resumes_add_only_new_turns(cfg, tmp_path, window)


@pytest.mark.parametrize("name", BURSTS)
def test_a_genuine_repeat_next_to_a_changed_message_is_kept(tmp_path, name):
    cfg = _config(tmp_path)
    live, replay, _changed = _burst(name)
    _resume(cfg, tmp_path, live)
    again = [dict(m, message_uid=f"again-{i}") for i, m in enumerate(replay[-4:])]
    rows = _resume(cfg, tmp_path, [_lcm_summary(), *replay, *again])
    assert rows[-4:] == _expected(again)
    assert rows.count(_expected(again)[3]) == 2


@pytest.mark.parametrize("name", BURSTS)
def test_a_changed_message_survives_compaction_and_the_next_resume(tmp_path, name):
    """Its row comes after its neighbours', so neither sources nor frontier may follow store order."""
    cfg = _config(tmp_path, fresh_tail_count=8)
    live, replay, _changed = _burst(name)
    _resume(cfg, tmp_path, live)
    window = [*replay, *_host_view(_turn(20))]
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest(window)
        before = _stored(cfg, tmp_path)
        compacted = engine.compress(window, force=True, current_tokens=50_000)
        cited = {i for node in engine._dag.get_session_nodes(SID) if node.source_type == "messages" for i in node.source_ids}
        kept = [m for m in compacted if m.get("message_uid") in {w["message_uid"] for w in window}]
        assert cited and kept
        own = engine._get_store_id_map_for_messages(kept)
        assert not cited & set(own.values())
        assert all(i > engine._last_compacted_store_id for i in own.values())
    finally:
        engine.shutdown()
    assert _stored(cfg, tmp_path) == before
    after = _resume(cfg, tmp_path, [*compacted, *_host_view(_turn(21))])
    assert after == before + _expected(_turn(21))


def _plain(role, content, uid=None, **extra):
    return {"role": role, "content": content, **({"message_uid": uid} if uid else {}), **extra}


def _contents(cfg, tmp_path):
    return [row[3] for row in _stored(cfg, tmp_path)]


def test_a_new_reply_without_an_id_behind_a_retry_is_kept(tmp_path):
    cfg = _config(tmp_path)
    start = [_plain("user", "Start", "u0", timestamp=LIVE), _plain("assistant", "Ready", "u1")]
    _resume(cfg, tmp_path, [*start, _plain("user", "Continue", "u2", timestamp=LIVE + 1), _plain("assistant", "OK")])
    retry = [*start, _plain("user", "Continue", "again", timestamp=LIVE + 2), _plain("assistant", "OK")]
    _resume(cfg, tmp_path, retry)
    assert _contents(cfg, tmp_path).count("OK") == 2


def test_an_edit_without_an_id_is_not_taken_for_an_older_message(tmp_path):
    cfg = _config(tmp_path)
    _resume(cfg, tmp_path, [_plain("user", "Continue", timestamp=LIVE), _plain("assistant", "One", "a1"),
                            _plain("user", "Wait, stop.", timestamp=LIVE + 5), _plain("assistant", "Two", "a2")])
    _resume(cfg, tmp_path, [_summary(), _plain("user", "Continue", timestamp=LIVE + 5), _plain("assistant", "Two", "a2")])
    assert _contents(cfg, tmp_path).count("Continue") == 2


def test_a_changed_secret_without_an_id_is_kept_and_settles(tmp_path):
    cfg = _config(tmp_path, sensitive_patterns_enabled=True, sensitive_patterns=["password_assignment"])
    last = _plain("user", "Next", "m1", timestamp=LIVE + 1)
    _resume(cfg, tmp_path, [_plain("user", "password=hunter2aaaa", timestamp=LIVE), last])
    counts = []
    for _ in range(5):
        _resume(cfg, tmp_path, [_summary(), _plain("user", "password=hunter2bbbb", timestamp=LIVE), last])
        counts.append(sum("password=" in text for text in _contents(cfg, tmp_path)))
    assert counts[0] == 2 and counts[2:] == [3, 3, 3]


def test_a_last_reply_without_an_id_settles_after_a_changed_request(tmp_path):
    cfg = _config(tmp_path)
    live = [_plain("user", "Task" + NOTE, "u0", timestamp=LIVE), _plain("assistant", "Working.", "u1"),
            _plain("user", "Status?", "u2", timestamp=LIVE + 1), _plain("assistant", "Done.")]
    _resume(cfg, tmp_path, live)
    for _ in range(4):
        _resume(cfg, tmp_path, [dict(live[0], content="Task"), *live[1:]])
    assert _contents(cfg, tmp_path).count("Done.") == 1


def _aborted_then_retried(cfg, tmp_path, window):
    """A leaf was published, but the host kept its old window; then it compacts again. Returns each leaf's sources."""
    for _ in range(2):
        engine = _engine(cfg, tmp_path)
        try:
            engine.ingest(deepcopy(window))
            engine.compress(deepcopy(window), force=True, current_tokens=50_000)
            leaves = [node.source_ids for node in engine._dag.get_session_nodes(SID) if node.source_type == "messages"]
            raw = engine._get_store_id_map_for_messages(window[-cfg.fresh_tail_count:])
            assert all(i > engine._last_compacted_store_id for i in raw.values())
        finally:
            engine.shutdown()
        window = window + _host_view(_turn(50 + _))
    return leaves


@pytest.mark.parametrize("redaction", [False, True])
def test_a_retried_compaction_does_not_summarize_a_message_twice(tmp_path, redaction):
    extra = dict(sensitive_patterns_enabled=True, sensitive_patterns=["password_assignment"]) if redaction else {}
    cfg = _config(tmp_path, fresh_tail_count=8, **extra)
    live = [m for k in range(1, 7) for m in _turn(k)]
    live[0]["content"] = "password=hunter2aaaa" if redaction else live[0]["content"] + NOTE
    _resume(cfg, tmp_path, live)
    replay = _host_view(deepcopy(live))
    if not redaction:
        replay[0]["content"] = "Request 1"
    _resume(cfg, tmp_path, [_lcm_summary(), *replay])
    leaves = _aborted_then_retried(cfg, tmp_path, replay)
    engine = _engine(cfg, tmp_path)
    try:
        uids = [uid for (uid,) in (engine._store._conn.execute(
            f"SELECT uid FROM {MESSAGE_UID_TABLE} WHERE store_id = ?", (i,)).fetchone() for leaf in leaves for i in leaf)]
    finally:
        engine.shutdown()
    assert len(leaves) == 2 and len(uids) == len(set(uids))


def test_a_leaf_cites_the_copy_whose_payload_file_is_readable(tmp_path):
    cfg = _config(tmp_path, large_output_externalization_enabled=True, large_output_externalization_threshold_chars=500)
    turn = _turn(1)
    _resume(cfg, tmp_path, turn)
    for file in tmp_path.rglob("*.json"):
        file.unlink()
    _resume(cfg, tmp_path, turn)
    engine = _engine(cfg, tmp_path)
    try:
        row = engine._store.get(engine._get_store_id_map_for_messages(turn)[id(turn[2])])
        assert engine._stored_payloads_verified(row, turn[2])
    finally:
        engine.shutdown()


def test_messages_without_an_id_are_not_cited_by_rows_of_named_ones(tmp_path):
    cfg = _config(tmp_path, fresh_tail_count=2)
    _resume(cfg, tmp_path, _pair("old", "Check status", "<think>Valve A leaked</think>OK"))
    engine = _engine(cfg, tmp_path)
    try:
        unnamed = [_plain("user", "Check status", timestamp=LIVE + 9), _plain("assistant", "OK")]
        engine._store.append_batch(SID, unnamed, conversation_id=CHAT)
        cited = engine._get_store_ids_for_messages(unnamed)
        assert [engine._store.get(i)["content"] for i in cited] == ["Check status", "OK"] and min(cited) > 2
    finally:
        engine.shutdown()


def test_a_saved_image_is_not_cited_by_an_older_result_with_its_text(tmp_path):
    cfg, turn = _config(tmp_path), _turn(1)
    _store_without_ids(cfg, tmp_path, [dict(turn[2], content=IMAGE_TEXT)])
    turn[2]["content"] = PARTS
    _resume(cfg, tmp_path, turn)
    saved = dict(turn[2], content=IMAGE_TEXT)
    engine = _engine(cfg, tmp_path)
    try:
        assert id(saved) not in engine._get_store_id_map_for_messages([*turn[:2], saved, turn[3]])
    finally:
        engine.shutdown()


@pytest.mark.parametrize("seed", range(60))
def test_random_chats_store_each_version_once_and_summarize_it_once(tmp_path, seed):
    """Turns, edits, saved notes and images, resends, undo, restarts, a second engine and compaction, in any order."""
    rnd = random.Random(seed)
    cfg = _config(tmp_path, fresh_tail_count=rnd.choice([4, 8]))
    engine, window, done = _engine(cfg, tmp_path), [], []
    try:
        for step in range(rnd.randint(15, 30)):
            op = rnd.choice(["turn", "turn", "turn", "restart", "edit", "image", "resend", "undo", "compact", "compact", "second"])
            done.append(op)
            requests = [i for i, m in enumerate(window) if m["role"] == "user" and m.get("message_uid", "-")[0] in "tr"]
            if op == "turn":
                window += _turn(step)
                if rnd.random() < 0.3:
                    window[-2]["content"] = [dict(PARTS[0], text=f"Image {step}"), PARTS[1]]
            elif op == "resend" and requests:
                window += [dict(m, message_uid=f"r{step}-{i}") for i, m in enumerate(deepcopy(window[requests[-1]:]))]
            elif op == "edit" and requests:
                at = rnd.choice(requests)
                window[at] = dict(window[at], content=f"{window[at]['content']} ({step})")
            elif op == "image":
                window = [dict(m, content=m["content"][0]["text"] + "\n[screenshot]") if isinstance(m["content"], list) else m
                          for m in window]
            elif op == "undo" and len(requests) > 2:
                window = window[:requests[-1]]
            elif op == "second" and window:
                other = _engine(cfg, tmp_path)
                other.on_session_end(SID, [])
                other.ingest(deepcopy(window))
                other.shutdown()
            if op in ("restart", "edit", "image", "undo"):  # the host saved a change; a new engine resumes the chat
                engine.shutdown()
                engine, window = _engine(cfg, tmp_path), _host_view(window)
            if not window:
                continue
            engine.ingest(deepcopy(window))
            before = {m.get("message_uid", "-") for m in window if "[screenshot]" not in str(m["content"])}
            if op == "compact":
                window = engine.compress(window, force=True, current_tokens=50_000)
                engine.ingest(deepcopy(window))
            rows = engine._store._conn.execute(f"SELECT store_id, uid, digest FROM {MESSAGE_UID_TABLE}").fetchall()
            versions = [(uid, digest) for _id, uid, digest in rows]
            assert len(versions) == len(set(versions)), ("stored twice", done)
            live = [m for m in window if m.get("message_uid", "-")[0] in "tr"]
            assert all(host_message_identity(m) in versions for m in live if "[screenshot]" not in str(m["content"])), ("lost", done)
            cited = [i for node in engine._dag.get_session_nodes(SID) if node.source_type == "messages" for i in node.source_ids]
            assert len(cited) == len(set(cited)), ("summarized twice", done)
            sources = {uid for store_id, uid, _digest in rows if store_id in cited}
            left = {uid for uid in before - {m.get("message_uid") for m in window} if uid[0] in "tr"}
            assert left <= sources, ("left out of the summary", done)
    finally:
        engine.shutdown()


def test_a_retried_compaction_gets_past_a_saved_image(tmp_path):
    """The first leaf cites no row for it, which must not reopen the messages behind it."""
    cfg = _config(tmp_path, fresh_tail_count=8)
    live = [m for k in range(1, 7) for m in _turn(k)]
    live[6]["content"] = PARTS
    _resume(cfg, tmp_path, live)
    replay = _host_view(deepcopy(live))
    replay[6]["content"] = IMAGE_TEXT
    cited = [i for leaf in _aborted_then_retried(cfg, tmp_path, replay) for i in leaf]
    assert len(cited) == len(set(cited))


def _sources(cfg, tmp_path, window, tail=2):
    """Compact once and return (texts each leaf cites, rows still raw that the frontier passed)."""
    engine = _engine(cfg, tmp_path)
    try:
        engine._config.fresh_tail_count = tail
        rows = engine._get_store_id_map_for_messages(window)
        engine.compress(window, force=True, current_tokens=50_000)
        leaves = [n for n in engine._dag.get_session_nodes(SID) if n.source_type == "messages"]
        passed = [m["content"] for m in window[-tail:] if rows.get(id(m), 0) <= engine._last_compacted_store_id]
        return [engine._store.get(i)["content"] for n in leaves for i in n.source_ids], passed
    finally:
        engine.shutdown()


def test_an_opening_summary_without_an_id_is_never_stored(tmp_path):
    cfg, turn = _chat(tmp_path, turns=2)
    system = _plain("system", "Be brief.", "sys")
    engine = _engine(cfg, tmp_path)
    summary = _stored_summary(engine)
    engine.shutdown()
    summary.pop("message_uid", None)
    for window in ([system, summary, *turn], [system, summary, dict(turn[0], content="Changed"), *turn[1:]]):
        for _ in range(3):
            _resume(cfg, tmp_path, window)
    assert summary["content"] not in _contents(cfg, tmp_path)


def test_a_changed_message_without_an_id_does_not_orphan_the_next_ones(tmp_path):
    cfg = _config(tmp_path)
    live = [_plain("user", "One?", "u0", timestamp=LIVE), _plain("assistant", "First"),
            _plain("user", "Two?", "u1", timestamp=LIVE + 1), _plain("assistant", "Second"),
            _plain("user", "Step 3", timestamp=LIVE + 2), _plain("assistant", "Third")]
    _resume(cfg, tmp_path, live)
    window = [live[0], _plain("assistant", "Edited"), *live[2:]]
    for _ in range(3):
        _resume(cfg, tmp_path, window)
    assert _contents(cfg, tmp_path) == [m["content"] for m in live] + ["Edited"]
    assert _sources(cfg, tmp_path, window) == (["One?", "Edited", "Two?", "Second"], [])


def test_a_new_turn_without_ids_behind_a_changed_request_is_kept(tmp_path):
    cfg = _config(tmp_path)
    live = [_plain("user", "Task" + NOTE, "u0", timestamp=LIVE), _plain("assistant", "Working.", "a0"),
            _plain("user", "Check A", timestamp=LIVE + 1), _plain("assistant", "OK")]
    _resume(cfg, tmp_path, live)
    window = [dict(live[0], content="Task"), live[1], _plain("user", "Check B", timestamp=LIVE + 2), _plain("assistant", "OK")]
    for _ in range(3):
        _resume(cfg, tmp_path, window)
    assert _contents(cfg, tmp_path)[4:] == ["Task", "Check B", "OK"]


def test_a_reply_edited_to_an_older_text_without_an_id_is_kept(tmp_path):
    cfg = _config(tmp_path)
    live = [_plain("user", "A?", "u1", timestamp=LIVE), _plain("assistant", "OK"), _plain("user", "B?", "u2", timestamp=LIVE + 1),
            _plain("assistant", "Failed"), _plain("user", "C?", "u3", timestamp=LIVE + 2), _plain("assistant", "Done", "a3")]
    _resume(cfg, tmp_path, live)
    window = [_lcm_summary(), live[2], _plain("assistant", "OK"), *live[4:]]
    for _ in range(3):
        _resume(cfg, tmp_path, window)
    assert _contents(cfg, tmp_path).count("OK") == 2


def test_a_last_request_without_an_id_that_repeats_an_older_one_settles(tmp_path):
    cfg = _config(tmp_path)
    window = [dict(_turn(1)[0], content="Continue"), *_turn(1)[1:], _plain("user", "Continue", timestamp=LIVE + 105)]
    for _ in range(4):
        _resume(cfg, tmp_path, window)
    assert _contents(cfg, tmp_path).count("Continue") == 2


def test_a_row_from_before_redaction_is_still_cited(tmp_path):
    pair = [_plain("user", "password=hunter2aaaa", "u1", timestamp=LIVE), _plain("assistant", "password=hunter2aaaa", "a1")]
    window = [*pair, *_pair("z", "Third?", "Underway.")]
    _resume(_config(tmp_path), tmp_path, window)
    cfg = _config(tmp_path, sensitive_patterns_enabled=True, sensitive_patterns=["password_assignment"])
    engine = _engine(cfg, tmp_path)
    try:
        engine.ingest(window)
        assert len(_leaf_contents(engine, pair, window[2:])) == 2
    finally:
        engine.shutdown()


REDACTION = dict(sensitive_patterns_enabled=True, sensitive_patterns=["password_assignment"])


def test_an_edited_result_that_reads_like_a_saved_image_is_kept_with_redaction(tmp_path):
    cfg = _config(tmp_path, **REDACTION)
    live = _turn(1) + _turn(2)
    live[2]["content"] = json.dumps(PARTS)  # text that looks like parts, not an image
    _resume(cfg, tmp_path, live)
    window = _host_view(deepcopy(live))
    window[2]["content"] = IMAGE_TEXT
    counts = [len(_resume(cfg, tmp_path, window)) for _ in range(3)]
    assert _contents(cfg, tmp_path).count(IMAGE_TEXT) == 1
    assert counts == [len(live) + 1] * 3


@pytest.mark.parametrize("where", ["payload-file", "reasoning", "reasoning-kept-tag"])
def test_rows_from_before_redaction_are_cited_from_files_and_reasoning(tmp_path, where):
    files = dict(large_output_externalization_enabled=True, large_output_externalization_threshold_chars=500)
    turn, at = _turn(1), 2 if where == "payload-file" else 3
    turn[at]["content"] = ("password=hunter2aaaa " + "x" * 5000 if where == "payload-file"
                           # Without the space, redaction takes the closing tag with the secret.
                           else f"<think>password=hunter2aaaa{' ' if where == 'reasoning-kept-tag' else ''}</think>Done.")
    window = [*turn, *_turn(2)]
    _resume(_config(tmp_path, **files), tmp_path, window)
    engine = _engine(_config(tmp_path, **files, **REDACTION), tmp_path)
    try:
        view = engine.ingest(window) or engine._redact_active_replay_messages(deepcopy(window))
        assert engine._store.get_session_count(SID) == len(window)
        assert engine._get_store_id_map_for_messages(view).get(id(view[at])) == at + 1
    finally:
        engine.shutdown()


def test_an_edit_that_quotes_the_same_file_is_not_taken_for_the_older_version(tmp_path):
    """Opening a stored row may show a quoted file reference, which must not be opened in turn."""
    cfg = _config(tmp_path, large_output_externalization_enabled=True, large_output_externalization_threshold_chars=500, **REDACTION)
    turns = _turn(1) + _turn(2)
    turns[2]["content"] = "log line " * 200
    _resume(cfg, tmp_path, turns[:4])
    engine = _engine(cfg, tmp_path)
    marker = engine._store.get_session_messages(SID)[2]["content"]
    engine.shutdown()
    assert extract_all_externalized_payload_refs(marker)
    turns[6]["content"] = f"Version A {marker} " + "x" * 5000
    _resume(cfg, tmp_path, turns)
    edited = dict(turns[6], content=f"Version B {marker}")
    engine = _engine(cfg, tmp_path)
    try:
        assert not engine._rows_of_messages([edited], citing=True)
        engine.ingest([*turns[:6], edited, turns[7]])
        row, = engine._rows_of_messages([edited], citing=True).values()
        assert "Version B" in row[0]["content"]
    finally:
        engine.shutdown()


def test_a_tool_call_with_only_redacted_reasoning_is_cited_once_cleaned(tmp_path):
    turn = _turn(1)
    turn[1]["content"] = "<think>password=hunter2aaaa </think>"
    window = [*turn, *_turn(2)]
    _resume(_config(tmp_path), tmp_path, window)
    engine = _engine(_config(tmp_path, **REDACTION), tmp_path)
    try:
        for content in ("", turn[1]["content"]):  # as LCM keeps it in context, and as the host replays it
            view = engine._redact_active_replay_messages([dict(turn[1], content=content)])[0]
            assert engine._reads_like_redacted_row(view, engine._store.get(2))
    finally:
        engine.shutdown()


def _file_marker(cfg, tmp_path, turn):
    """Store ``turn`` with its result in a file; return the marker that stands for it."""
    turn[2]["content"] = "log line " * 200
    _resume(cfg, tmp_path, turn)
    engine = _engine(cfg, tmp_path)
    marker = engine._store.get_session_messages(SID)[2]["content"]
    engine.shutdown()
    assert extract_all_externalized_payload_refs(marker)
    return marker


@pytest.mark.parametrize("extra", [{}, REDACTION], ids=["plain", "redaction"])
@pytest.mark.parametrize("at", [4, 6, 7], ids=["request", "result", "reply"])
def test_an_edit_next_to_a_quoted_file_is_not_covered_by_the_older_version(tmp_path, extra, at):
    cfg = _config(tmp_path, large_output_externalization_enabled=True, large_output_externalization_threshold_chars=500, **extra)
    turns = _turn(1) + _turn(2)
    marker = _file_marker(cfg, tmp_path, turns[:4])
    turns[at]["content"] = f"Version A {marker}"
    _resume(cfg, tmp_path, turns)
    edited = dict(turns[at], content=f"Version B {marker}")
    engine = _engine(cfg, tmp_path)
    try:
        assert not engine._rows_of_messages([edited], citing=True)
        engine._dag.add_node(SummaryNode(session_id=SID, depth=0, summary="Older.", source_ids=[at + 1], source_type="messages"))
        engine.ingest([*turns[:at], edited, *turns[at + 1:]])
        assert id(edited) not in engine._summarized_rows_of_messages([edited])
        row = engine._store.get(engine._get_store_id_map_for_messages([edited])[id(edited)])
        assert row["content"] == edited["content"]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("case", ["file-in-tool-call", "parts", "quoted-file"])
def test_rows_from_before_redaction_are_cited_whatever_their_form(tmp_path, case):
    files = dict(large_output_externalization_enabled=True, large_output_externalization_threshold_chars=500)
    before, turn = _config(tmp_path, **files), _turn(2)
    marker = _file_marker(before, tmp_path, _turn(1))
    at = {"file-in-tool-call": 1, "parts": 0, "quoted-file": 3}[case]
    if case == "file-in-tool-call":
        turn[1]["content"] = "password=hunter2aaaa"
        turn[1]["tool_calls"][0]["function"]["arguments"] = json.dumps({"img": "data:image/png;base64," + "A" * 4000})
    elif case == "parts":
        turn[0]["content"] = [{"type": "text", "text": 'password="hunter2aaaa"'}]
    else:
        turn[3]["content"] = f"<think>password=hunter2aaaa </think>See {marker}"
    first = _turn(1)
    first[2]["content"] = "log line " * 200
    window = [*first, *turn]
    _resume(before, tmp_path, window)
    engine = _engine(_config(tmp_path, **files, **REDACTION), tmp_path)
    try:
        view = engine.ingest(window) or engine._redact_active_replay_messages(deepcopy(window))
        assert "hunter2aaaa" not in str(view[4 + at])
        assert engine._get_store_id_map_for_messages(view).get(id(view[4 + at])) == 5 + at
    finally:
        engine.shutdown()


@pytest.mark.parametrize("wrap", [
    lambda text: text,
    lambda text: [text],
    lambda text: [{"type": "text", "text": text}],
    lambda text: [{"type": "output_text", "content": text}],
    lambda text: [{"type": "text", "text": {"value": text}}],
    lambda text: [{"type": "text", "content": {"content": text}}],
], ids=["text", "list", "part", "content-part", "nested-value", "nested-content"])
def test_a_result_shortened_to_its_file_marker_is_cited(tmp_path, wrap):
    cfg = _config(tmp_path, large_output_externalization_enabled=True, large_output_externalization_threshold_chars=1_000_000,
                  large_output_active_replay_stubbing_enabled=True, large_output_active_replay_stub_threshold_tokens=5)
    window = _turn(1) + _turn(2)
    window[2]["content"] = wrap("payload " * 40)
    engine = _engine(cfg, tmp_path)
    try:
        view = engine._ingest_messages(window)
        refs = extract_all_externalized_payload_refs(json.dumps(view[2]["content"]))
        assert refs and "payload payload" not in str(view[2]["content"])
        assert engine._get_store_id_map_for_messages(view).get(id(view[2])) == 3
        marker = view[2]["content"]
        while not isinstance(marker, str):
            marker = marker[0] if isinstance(marker, list) else next(v for k, v in marker.items() if k != "type")
        edited = dict(view[2], content=wrap("Version B " + marker))
        assert not engine._rows_of_messages([edited], citing=True)
    finally:
        engine.shutdown()


FILES = dict(large_output_externalization_enabled=True, large_output_externalization_threshold_chars=500)


def test_a_reply_with_reasoning_a_quoted_file_and_an_image_matches_its_row(tmp_path):
    cfg = _config(tmp_path, **FILES)
    window = _turn(1) + _turn(2)
    marker = _file_marker(cfg, tmp_path, window[:4])
    window[7]["content"] = f"<think>plan</think>See {marker} data:image/png;base64," + "A" * 300
    counts = [len(_resume(cfg, tmp_path, window)) for _ in range(3)]
    assert counts == [len(window)] * 3
    engine = _engine(cfg, tmp_path)
    try:
        for citing in (False, True):
            rows = engine._rows_of_messages([window[7]], citing=citing)
            assert [row["store_id"] for row in rows.get(id(window[7]), [])] == [8]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("at, wrap", [
    (4, lambda text: text), (7, lambda text: text),
    *((at, lambda text: [{"type": "text", "text": text}]) for at in (4, 6, 7)),
], ids=["request", "reply", "request-part", "result-part", "reply-part"])
def test_an_edit_down_to_a_file_marker_is_not_covered_by_the_older_version(tmp_path, at, wrap):
    cfg = _config(tmp_path, **FILES)
    window = _turn(1) + _turn(2)
    marker = _file_marker(cfg, tmp_path, window[:4])
    window[at]["content"] = "log line " * 200  # what the quoted file holds
    _resume(cfg, tmp_path, window)
    edited = dict(window[at], content=wrap(marker))
    engine = _engine(cfg, tmp_path)
    try:
        engine._dag.add_node(SummaryNode(session_id=SID, depth=0, summary="Older.", source_ids=[at + 1], source_type="messages"))
        engine.ingest([*window[:at], edited, *window[at + 1:]])
        assert engine._store.get_session_count(SID) == len(window) + 1
        assert id(edited) not in engine._summarized_rows_of_messages([edited])
        assert engine._get_store_id_map_for_messages([edited])[id(edited)] == len(window) + 1
    finally:
        engine.shutdown()


@pytest.mark.parametrize("wrap", [lambda text: text, lambda text: [{"type": "text", "text": text}]], ids=["text", "part"])
def test_a_row_from_before_redaction_that_is_only_a_quoted_marker_is_cited(tmp_path, wrap):
    before = _config(tmp_path, **FILES)
    window = _turn(1) + _turn(2)
    marker = _file_marker(before, tmp_path, window[:4])
    window[5]["content"] = wrap(marker)
    window[5]["tool_calls"][0]["function"]["arguments"] = json.dumps({"command": "login password=hunter2aaaa"})
    _resume(before, tmp_path, window)
    engine = _engine(_config(tmp_path, **FILES, **REDACTION), tmp_path)
    try:
        view = engine._redact_active_replay_messages(deepcopy(window))
        assert "hunter2aaaa" not in str(view[5])
        assert engine._get_store_id_map_for_messages(view).get(id(view[5])) == 6
    finally:
        engine.shutdown()
