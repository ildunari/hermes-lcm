"""Synthetic desktop transcript replay at the first ingest of a fresh engine."""
from contextlib import contextmanager
from copy import deepcopy
import json
import tempfile

import pytest

from hermes_lcm import message_patterns
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine


@contextmanager
def _desktop(tmp_path, session="desktop-thread", *, externalize=False, **options):
    config = LCMConfig(database_path=str(tmp_path / "lcm.db"),
                       large_output_externalization_enabled=externalize,
                       large_output_externalization_path=str(tmp_path / "outputs"), **options)
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    try:
        engine.on_session_start(session, conversation_id="desktop-chat", platform="desktop")
        yield engine
    finally:
        engine.shutdown()


def _rows(engine, session="desktop-thread"):
    # Page through public exact recall, including row identity and tool fields.
    rows = []
    while True:
        page = json.loads(engine.handle_tool_call("lcm_load_session", {
            "session_id": session,
            "after_store_id": rows[-1]["store_id"] if rows else 0,
            "limit": 100,
        }))
        rows.extend(page["messages"])
        if page["next_cursor"] is None:
            return rows


def _turn(n, *, parallel=False):
    ids = [f"call-{n}-a", f"call-{n}-b"] if parallel else [f"call-{n}-a"]
    return [
        {"role": "user", "content": "Run that again."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
            for call_id in ids
        ]},
        *({"role": "tool", "tool_call_id": call_id, "content": "same result"} for call_id in ids),
        {"role": "assistant", "content": "Done."},
    ]


def _payloads(messages):
    return [(m["role"], m["content"], m.get("tool_call_id"), m.get("tool_calls")) for m in messages]


@pytest.mark.parametrize("host_stamped", [False, True], ids=["no-host-timestamps", "host-timestamps"])
def test_repeated_cold_uncompacted_desktop_ingests_only_new_turns(tmp_path, host_stamped):
    def desktop_turn(n):
        turn = _turn(n, parallel=True)
        if host_stamped:
            for offset, msg in enumerate(turn):
                msg["timestamp"] = 1_700_000_000 + 10 * n + offset
        return turn

    # Repeated user/assistant text and identical result bytes, but distinct call IDs.
    history = [msg for n in range(1, 32) for msg in desktop_turn(n)]
    with _desktop(tmp_path) as engine:
        # Without host stamps, a turn beyond the old duplicate must also
        # match. A trailing copy alone is indistinguishable from a new turn.
        engine.ingest(deepcopy(history if host_stamped else history[:-5]))
        engine._store.append_batch("desktop-thread", history[:10], conversation_id="desktop-chat")
        if not host_stamped:
            engine.ingest(deepcopy(history))
        before = _rows(engine)
    assert len(before) == 165

    for n in (32, 33, 34):
        followup = desktop_turn(n)
        history.extend(followup)
        with _desktop(tmp_path) as engine:
            engine.ingest(deepcopy(history))
            after = _rows(engine)
            assert after[:len(before)] == before
            assert _payloads(after[len(before):]) == _payloads(followup)
            before = after


@pytest.mark.parametrize("change", [
    "same-user", "same-user-at-durable-end", "edited-user",
    "edited-call", "edited-result", "reordered-results", "reused-call-id", "foreign-turn",
])
def test_cold_replay_preserves_everything_after_last_proven_turn(tmp_path, change):
    history = [*_turn(1), *_turn(2)]
    # The host identifies the start of this replay even if the next turn
    # has changed. Without that evidence it could be an entirely new batch.
    history[0]["timestamp"] = 1_700_000_000
    later = _turn(1) if change == "reused-call-id" else _turn(3, parallel=True)
    with _desktop(tmp_path) as engine:
        durable = later[:1] if change == "same-user-at-durable-end" else later
        engine.ingest(deepcopy([*history, *durable]))
        before = _rows(engine)

    incoming = deepcopy(later)
    if change in {"same-user", "same-user-at-durable-end"}:
        incoming = incoming[:1]  # Byte-identical to the next stored user, not proven to be that occurrence.
    elif change == "edited-user":
        incoming[0]["content"] += " Edited."
    elif change == "edited-call":
        incoming[1]["tool_calls"][0]["function"]["arguments"] = '{"edited":true}'
    elif change == "edited-result":
        incoming[2]["content"] = "edited result"
    elif change == "foreign-turn":
        incoming[1]["session_id"] = "other-thread"
    elif change == "reordered-results":
        incoming[2], incoming[3] = incoming[3], incoming[2]

    with _desktop(tmp_path) as engine:
        engine.ingest([*deepcopy(history), *deepcopy(incoming)])
        after = _rows(engine)
        assert after[:len(before)] == before
        assert _payloads(after[len(before):]) == _payloads(incoming)


@pytest.mark.parametrize("case", [
    "alone", "followup", "same-next-user", "edited-result", "two-copies", "trailing-copy",
])
def test_new_batch_matching_only_the_start_of_a_longer_chat_is_kept(tmp_path, case):
    # A new engine can receive just the latest turn, with a reused call ID
    # and no host timestamps. The later exchange rules out a full replay.
    prefix = _turn(1)
    later = [{"role": "user", "content": "Other"}, {"role": "assistant", "content": "Answer"}]
    extra = []
    if case == "followup":
        extra = [{"role": "user", "content": "Next"}]
    elif case == "two-copies":
        later = _turn(1)
    elif case == "trailing-copy":
        prefix.extend(_turn(2))
        later = _turn(1)
        extra = _turn(3)
    elif case in {"same-next-user", "edited-result"}:
        prefix.extend(_turn(2))
        later = _turn(3, parallel=True)
        extra = deepcopy(later[:1] if case == "same-next-user" else later)
        if case == "edited-result":
            extra[2]["content"] = "edited result"
    with _desktop(tmp_path) as engine:
        engine.ingest(deepcopy(prefix + later))
        before = _rows(engine)
    incoming = prefix + extra
    with _desktop(tmp_path) as engine:
        engine.ingest(deepcopy(incoming))
        after = _rows(engine)
        assert after[:len(before)] == before
        assert _payloads(after[len(before):]) == _payloads(incoming)


def test_cold_replay_does_not_credit_a_different_session(tmp_path):
    history = [*_turn(1), *_turn(2)]
    with _desktop(tmp_path, "other-thread") as engine:
        engine.ingest(deepcopy(history))
    with _desktop(tmp_path) as engine:
        engine.ingest([{"role": "user", "content": "Independent desktop session."}])
    with _desktop(tmp_path) as engine:
        engine.ingest(deepcopy(history))
        assert [row["content"] for row in _rows(engine)] == [
            "Independent desktop session.", *(msg["content"] for msg in history),
        ]


@pytest.mark.parametrize("kind", [
    "long", "long-saved", "long-cleaned", "ordinary-tail", "per-turn-id", "reissued", "distinct-results",
])
def test_no_shorter_cursor_for_intact_history(tmp_path, monkeypatch, kind):
    saved = kind in {"long-saved", "long-cleaned"}
    if kind == "long" or saved:
        history = [msg for n in range(135) for msg in _turn(n)]
        if saved:
            _, _, history[6]["content"] = _persisted_result(tmp_path, monkeypatch, "call-1-a")
            history.insert(9, {"role": "assistant", "content": "<think>silent</think>"})
            for i, msg in enumerate(history):
                msg["timestamp"] = 1_700_000_000 + i
    elif kind in {"per-turn-id", "reissued", "distinct-results"}:
        history = []
        for command in ("one", "two", "three" if kind == "per-turn-id" else "one"):
            turn = _turn(1)
            turn[1]["tool_calls"][0]["function"]["arguments"] = json.dumps({"command": command})
            history.extend(turn)
        if kind == "distinct-results":
            history[-2]["content"] = "updated result"
        if kind == "reissued":
            for i, msg in enumerate(history):
                msg["timestamp"] = 1_700_000_000 + i
    else:
        history = _turn(1) + [
            {"role": "user", "content": "First"}, {"role": "user", "content": "One more detail"},
            {"role": "assistant", "content": "<think>hidden</think>One"},
            {"role": "user", "content": "Second"}, {"role": "assistant", "content": "Two"},
        ]
    with _desktop(tmp_path, externalize=saved) as engine:
        engine.ingest(deepcopy(history))
        before = _rows(engine)
        if saved:
            assert before[6]["content"].startswith("[Externalized tool output:")
    if kind == "long-cleaned":
        history.pop(9)
    if kind == "reissued":
        for msg in history:
            if msg["role"] != "user":
                del msg["timestamp"]  # Gateway keeps the distinct request stamps.
    if kind == "ordinary-tail":
        history[6]["content"] = "One"
    with _desktop(tmp_path) as engine:
        followup = _turn(150)
        engine.ingest(deepcopy(history + followup))
        after = _rows(engine)
        assert after[:len(before)] == before
        assert _payloads(after[len(before):]) == _payloads(followup)


def _persisted_result(tmp_path, monkeypatch, call_id):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    path = tmp_path / "hermes-results" / f"{call_id}.txt"
    path.parent.mkdir()
    result = "Synthetic result: " + "test result " * 1000
    path.write_text(result, encoding="utf-8")
    marker = (
        "<persisted-output>\n"
        f"This tool result was too large ({len(result):,} characters, 12 KB).\n"
        f"Full output saved to: {path}\n"
        "Use the read_file tool with offset and limit to access specific sections of this output.\n\n"
        f"Preview (first 30 chars):\n{result[:30]}\n...\n</persisted-output>"
    )
    return path, result, marker


@pytest.mark.parametrize("change", ["intact", "missing", "rewritten", "restamped", "restamped-first"])
def test_persisted_output_in_middle_requires_the_same_result(tmp_path, monkeypatch, change):
    history = _turn(1) + _turn(2) + _turn(3)
    path, result, history[6]["content"] = _persisted_result(tmp_path, monkeypatch, "call-2-a")
    history[6]["timestamp"] = 1700000000
    if change == "restamped-first":
        history = history[4:]
    with _desktop(tmp_path, externalize=True) as engine:
        engine.ingest(deepcopy(history))
        before = _rows(engine)
    if change == "missing":
        path.unlink()
    elif change == "rewritten":
        path.write_text(result[:-1] + "!", encoding="utf-8")  # Same preview and length.
    elif change == "restamped":
        history[6]["timestamp"] += 100
    elif change == "restamped-first":
        history[2]["timestamp"] += 100
    followup = _turn(4)[:1]
    with _desktop(tmp_path, externalize=True) as engine:
        engine.ingest(history + followup)
        after = _rows(engine)
        assert after[:len(before)] == before
        added = after[len(before):]
        assert _payloads(added[-1:]) == _payloads(followup)
        if change == "intact":
            assert len(added) == 1
        else:
            assert any(row.get("tool_call_id") == "call-2-a" for row in added)


@pytest.mark.parametrize("case", ["timestamp-added", "sidecar", "changed-sidecar", "old-copies"])
def test_reopen_compacted_desktop_with_persisted_tail(tmp_path, case):
    # Durable host replay can acquire timestamps on reload. LCM can store
    # large results and message bodies separately from the message row.
    history = _turn(1)[1:] + _turn(2) + _turn(3)
    if "sidecar" in case:
        history[3]["content"] = "large message " * 4000
        history[5]["content"] = "large tool result " * 3000
    with _desktop(tmp_path, externalize=True) as engine:
        engine.ingest(_turn(0) + deepcopy(history))
        if case == "old-copies":
            engine._store.append_batch("desktop-thread", history, conversation_id="desktop-chat")
        engine._store.append("desktop-thread", {"role": "tool", "tool_call_id": "orphan", "content": "late"},
                             conversation_id="desktop-chat")
        before = _rows(engine)
        if "sidecar" in case:
            assert len(before[9]["content"]) < 512
    if case == "timestamp-added":
        for i, msg in enumerate(history):
            msg.update(timestamp=1700000000 + i, _db_persisted=True, message_uid=f"uid-{i}")
    if case == "changed-sidecar":
        history[5]["content"] = "replacement result"
    scaffold = {"role": "user", "content": "[Recent Summary (d0, node 1)] brief [Expand for details: tools]"}
    with _desktop(tmp_path, externalize=True) as engine:
        engine.ingest([scaffold] + deepcopy(history) + _turn(4))
        after = _rows(engine)
        assert after[:len(before)] == before
        if case == "changed-sidecar":
            assert "replacement result" in [row["content"] for row in after[len(before):]]
        else:
            assert _payloads(after[len(before):]) == _payloads(_turn(4))


@pytest.mark.parametrize("repeat", [False, True], ids=["exact-replay", "restamped-turn"])
def test_ignored_timestamp_is_not_occurrence_evidence(tmp_path, monkeypatch, repeat):
    from .test_oversized_turn import _StdlibRegexEngine

    if message_patterns._regex_engine is None:
        monkeypatch.setattr(message_patterns, "_regex_engine", _StdlibRegexEngine)
    ignored = {"role": "user", "content": "HEARTBEAT", "timestamp": 1700000000}
    turn = [dict(msg, timestamp=1700000010 + i) for i, msg in enumerate(_turn(1))]
    options = {"ignore_message_patterns": ["^HEARTBEAT$"]}
    with _desktop(tmp_path, **options) as engine:
        engine.ingest([ignored, *deepcopy(turn)])
        before = _rows(engine)
        assert _payloads(before) == _payloads(turn)
    if repeat:
        turn[2]["timestamp"] += 100  # Only the aligned result distinguishes this occurrence.
    with _desktop(tmp_path, **options) as engine:
        engine.ingest([ignored, *turn])
        after = _rows(engine)
        assert after[:len(before)] == before
        assert _payloads(after[len(before):]) == (_payloads(turn) if repeat else [])


@pytest.mark.parametrize("filter_at_ingest", [True, False])
def test_cold_replay_across_nonliteral_middle(tmp_path, monkeypatch, filter_at_ingest):
    from .test_oversized_turn import _StdlibRegexEngine

    if message_patterns._regex_engine is None:
        monkeypatch.setattr(message_patterns, "_regex_engine", _StdlibRegexEngine)
    options = {"ignore_message_patterns": ["^HEARTBEAT$"]}
    quoted = "[LCM sensitive redaction: name=password_assignment; chars=9; bytes=9]"
    hidden = {"role": "assistant", "content": "<think>hidden</think>"}
    history = [
        *_turn(1), hidden, {"role": "user", "content": "HEARTBEAT"},
        {"role": "user", "content": [{"type": "text", "text": "caption"}]},
        {"role": "developer", "content": "instructions"},
        {"role": "user", "content": "[Externalized LCM literal] Explain [Externalized LCM text."},
        {"role": "user", "content": quoted},
        {"role": "user", "content": "data:image/png;base64," + "QUJD" * 1500}, *_turn(2),
    ]
    history[-2]["content"] = "HEARTBEAT"  # The result of the second call is filtered too.
    history.extend(_turn(3))
    history[-2]["content"] = quoted
    with _desktop(tmp_path, **(options if filter_at_ingest else {})) as engine:
        engine.ingest(deepcopy(history))
        before = _rows(engine)
        assert len(before) == len(history) - (2 if filter_at_ingest else 0)
    history.remove(hidden)
    followup = [{"role": "user", "content": "new request"}]
    with _desktop(tmp_path, **options) as engine:
        engine.ingest(history + followup)
        after = _rows(engine)
        assert after[:len(before)] == before
        assert _payloads(after[len(before):]) == _payloads(followup)


@pytest.mark.parametrize("change", ["different-content", "missing", "changed-file", "restamped"])
def test_media_replay_requires_intact_durable_evidence(tmp_path, change):
    media = {"role": "user", "content": "data:image/png;base64," + "QUJD" * 1500, "timestamp": 1700000000}
    history = _turn(1) + _turn(2)
    if change == "changed-file":
        history[0] = media  # No earlier group to protect the fallback cursor.
    else:
        history.insert(4, media)
    with _desktop(tmp_path) as engine:
        engine.ingest(deepcopy(history))
        before = _rows(engine)
    path, = (tmp_path / "outputs").glob("*ingest_payload*.json")
    if change == "missing":
        path.unlink()
    elif change == "restamped":
        media["timestamp"] += 1
    else:
        media["content"] = media["content"][:-4] + "REVG"
        if change == "changed-file":
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["content"] = payload["content"][:-4] + "REVG"
            path.write_text(json.dumps(payload), encoding="utf-8")
    with _desktop(tmp_path) as engine:
        engine.ingest(history)
        added = _rows(engine)[len(before):]
        assert any(row.get("tool_call_id") == "call-2-a" for row in added)


@pytest.mark.parametrize("filtered", [False, True], ids=["result-pending", "result-filtered"])
def test_resume_while_tool_result_is_outstanding(tmp_path, monkeypatch, filtered):
    from .test_oversized_turn import _StdlibRegexEngine

    if message_patterns._regex_engine is None:
        monkeypatch.setattr(message_patterns, "_regex_engine", _StdlibRegexEngine)
    options = {"ignore_message_patterns": ["^HEARTBEAT$"]} if filtered else {}
    ping = _turn(2)
    ping[0]["content"] = "ping"
    ping[2]["content"] = "HEARTBEAT"
    history = _turn(1) + ping[:3 if filtered else 2]
    with _desktop(tmp_path, **options) as engine:
        engine.ingest(deepcopy(history))
        before = _rows(engine)
        assert _payloads(before) == _payloads(history[:6])
    with _desktop(tmp_path, **options) as engine:
        engine.ingest(_turn(1) + deepcopy(ping))
        after = _rows(engine)
        assert after[:len(before)] == before
        assert _payloads(after[len(before):]) == _payloads(ping[3 if filtered else 2:])


def test_conflicting_host_timestamps_keep_repeated_turn(tmp_path):
    history = _turn(1) + _turn(2)
    for i, msg in enumerate(history):
        msg.update(timestamp=1700000000 + i, _db_persisted=True, message_uid=f"uid-{i}")
    with _desktop(tmp_path) as engine:
        engine.ingest(deepcopy(history))
        before = _rows(engine)
    # Gateway reload keeps the user's timestamp but strips it from calls,
    # results and replies. The intact transcript must still be a no-op.
    for msg in history:
        if msg["role"] != "user":
            del msg["timestamp"]
    with _desktop(tmp_path) as engine:
        engine.ingest(deepcopy(history))
        assert _rows(engine) == before
    later = deepcopy(history[4:])
    for i, msg in enumerate(later):
        msg["message_uid"] = f"other-{i}"
    later[0]["timestamp"] += 100
    with _desktop(tmp_path) as engine:
        engine.ingest(deepcopy(history[:4]) + later)
        assert _payloads(_rows(engine)[len(before):]) == _payloads(later)


@pytest.mark.parametrize("layout", ["longer", "scaffolded", "bare"])
def test_new_timestamp_on_identical_turn_is_not_reload_evidence(tmp_path, layout):
    # Short, newly completed turns can arrive already stamped by the host.
    first = _turn(1)
    with _desktop(tmp_path) as engine:
        engine.ingest((_turn(0) if layout == "longer" else []) + deepcopy(first))
        before = _rows(engine)
        then = engine._store.get_session_tail("desktop-thread", limit=1)[0]["ingested_at"]
    later = [dict(msg, timestamp=then + 1000 + i, message_uid=f"fresh-{i}", _db_persisted=True)
             for i, msg in enumerate(first)]
    scaffold = {"role": "user", "content": "[Recent Summary (d0, node 1)] brief [Expand for details: tools]"}
    with _desktop(tmp_path) as engine:
        engine.ingest(later if layout == "bare" else [scaffold, *later])
        assert _payloads(_rows(engine)[len(before):]) == _payloads(later)


@pytest.mark.parametrize("kind,restamp", [
    ("pending", False), ("pending", True), ("password", False), ("protected", True),
    ("protected", False), ("media", False), ("structured", False),
])
def test_full_replay_after_tool_group_requires_matching_occurrences(tmp_path, kind, restamp):
    options = dict(externalize=True, large_output_externalization_threshold_chars=300,
                   sensitive_patterns_enabled=True)
    image = "data:image/png;base64," + "QUJD" * 1400
    content = {
        "pending": "A",
        "password": "password = " + "synthetic" * 2,
        "protected": "password = " + "synthetic" * 2,
        "media": image,
        "structured": [{"type": "image_url", "image_url": {"url": image}}],
    }[kind]
    history = _turn(1) + [{"role": "user", "content": content}, {"role": "assistant", "content": "B"}]
    if kind == "pending":
        history.append({"role": "user", "content": "C"})
    target = len(history) - 1 if kind == "pending" else 4
    if restamp:
        history[0]["timestamp"] = 1_699_999_999
        history[target]["timestamp"] = 1_700_000_000
    with _desktop(tmp_path, **options) as engine:
        engine.ingest(deepcopy(history))
        before = _rows(engine)
    if kind == "protected":
        history[4]["content"] = before[4]["content"]
    if restamp:
        history[target]["timestamp"] += 10
    with _desktop(tmp_path, **options) as engine:
        engine.ingest(deepcopy(history))
        after = _rows(engine)
    if restamp:
        assert _payloads(after[len(before):]) == _payloads(before[target:])
    else:
        assert after == before


def test_cleaned_replies_match_verified_stored_payloads(tmp_path):
    from hermes_lcm.sanitize import _clean_active_assistant_message

    image = "data:image/png;base64," + "QUJD" * 1400
    history = _turn(1) + [
        {"role": "user", "content": "Preview"},
        {"role": "assistant", "content": "<think>internal</think>" + image},
        {"role": "assistant", "content": "<think>" + "hidden " * 2000 + "</think>"},
    ] + _turn(2)
    with _desktop(tmp_path, externalize=True) as engine:
        engine.ingest(deepcopy(history))
        before = _rows(engine)
        assert "ingest payload" in before[5]["content"] and "Externalized" in before[6]["content"]
    active = [clean for msg in history if (clean := _clean_active_assistant_message(msg)) is not None]
    assert active[5]["content"] == image and len(active) == len(history) - 1
    with _desktop(tmp_path, externalize=True) as engine:
        engine.ingest(active)
        assert _rows(engine) == before


@pytest.mark.parametrize("reply", ["", "<think>silent</think>"], ids=["empty", "reasoning"])
@pytest.mark.parametrize("follow", [False, True], ids=["reload", "new-turn"])
def test_omitted_final_reply_keeps_the_matched_user_once(tmp_path, reply, follow):
    history = [{"role": "system", "content": "Test assistant"}] + _turn(1) + [
        {"role": "user", "content": "Unique follow-up"},
        {"role": "assistant", "content": reply},
    ]
    with _desktop(tmp_path) as engine:
        engine.ingest(deepcopy(history))
        before = _rows(engine)
    assert _payloads(before) == _payloads(history)

    # The host omitted only the final assistant. A new occurrence of the
    # very same user text still has to be stored, exactly once.
    extra = [history[-2]] if follow else []
    with _desktop(tmp_path) as engine:
        engine.ingest(deepcopy(history[:-1] + extra))
        after = _rows(engine)
    assert after[:len(before)] == before
    assert _payloads(after[len(before):]) == _payloads(extra)


@pytest.mark.parametrize("turns", [1, 129])
def test_ambiguous_unanswered_run_keeps_every_request(tmp_path, turns):
    history = [msg for n in range(turns) for msg in _turn(n)]
    history.extend([{"role": "user", "content": "password = " + "synthetic" * 2}, _turn(1)[0]])
    with _desktop(tmp_path, sensitive_patterns_enabled=True) as engine:
        engine.ingest(deepcopy(history))
        before = _rows(engine)
        assert "sensitive redaction" in before[-2]["content"]
    history[-2]["content"] = "password = " + "different" * 2
    with _desktop(tmp_path, sensitive_patterns_enabled=True) as engine:
        engine.ingest(history)
        assert _payloads(_rows(engine)[len(before):]) == _payloads(before[-2:])


def test_repeated_unanswered_request_survives_protected_replay(tmp_path):
    request = "api_key=" + "example" * 4
    history = _turn(1) + _turn(2) + [{"role": "user", "content": request}]
    history[0]["content"] = history[6]["content"] = history[7]["content"] = request
    history[5]["tool_calls"][0]["function"]["arguments"] = json.dumps({"api_key": "example" * 4})
    with _desktop(tmp_path, sensitive_patterns_enabled=True) as engine:
        engine.ingest(deepcopy(history))
        before = _rows(engine)
        assert before[0]["content"] != request
    with _desktop(tmp_path, sensitive_patterns_enabled=True) as engine:
        engine.ingest(history)
        assert _payloads(_rows(engine)[len(before):]) == _payloads(before[-1:])


def test_replay_of_escaped_parts_and_returned_placeholders(tmp_path):
    wrapped = "\n".join(["QUJDREVG" * 9] * 100)
    options = dict(externalize=True, large_output_externalization_threshold_chars=12000)
    history = _turn(1) + _turn(2)
    history[4]["content"] = [{"text": wrapped}]
    history[5]["tool_calls"][0]["function"]["arguments"] = json.dumps({"image": wrapped})
    history[6]["content"] = "large tool result " * 1500
    history[7]["content"] = "repeated " * 11000
    with _desktop(tmp_path, **options) as engine:
        engine.ingest(deepcopy(history))
        before = _rows(engine)
        assert "ingest payload" in before[4]["content"] and "ingest payload" in str(before[5]["tool_calls"])
        assert "Externalized tool" in before[6]["content"] and "quarantined" in before[7]["content"]
    for i in (6, 7):
        history[i]["content"] = before[i]["content"]
    with _desktop(tmp_path, **options) as engine:
        engine.ingest(history)
        assert _rows(engine) == before


@pytest.mark.parametrize("change", ["edit", "missing"])
def test_full_replay_requires_exact_media_bytes(tmp_path, change):
    options = dict(externalize=True, large_output_externalization_threshold_chars=300)
    image = "data:image/png;base64," + "QUJD" * 1400
    history = _turn(1) + [{"role": "user", "content": image}, {"role": "assistant", "content": "B"}]
    history[0]["timestamp"] = 1_700_000_000
    with _desktop(tmp_path, **options) as engine:
        engine.ingest(deepcopy(history))
        before = _rows(engine)
    if change == "edit":
        history[4]["content"] = image[:-4] + "WFla"
    else:
        next((tmp_path / "outputs").glob("*media_payload*.json")).unlink()
    with _desktop(tmp_path, **options) as engine:
        engine.ingest(deepcopy(history))
        assert [row["role"] for row in _rows(engine)[len(before):]] == ["user", "assistant"]
