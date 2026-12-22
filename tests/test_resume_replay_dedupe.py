"""Cold resume of a compacted chat whose store already holds earlier replay copies.

Shape taken from Buffy's Bot Chat and Telegram stores (Dec 8 to Dec 22): after a
gateway restart, a nightly update or idle agent eviction (scale-to-zero after two
minutes) a fresh engine receives ``[summary scaffold, fresh tail..., new turn]``.
Builds before this fix re-appended the whole tail on every resume. Those copies
stay in the store, so the replay's first tool call then occurs several times in
the stored tail. The ordered replay walk still aligned the replay with the last
copy through the durable end, but a final guard compared each earlier copy over
the full replay length, ran into the following copy, and rejected the match. Each
rejected resume appended another copy, so the duplicate rate never fell.

Every test here checks both directions: an exact replay adds only the genuinely
new rows, and nothing a user actually sent is dropped.
"""

import json
import types
from copy import deepcopy

import pytest

from hermes_lcm import escalation
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

SID = "resume-replay-session"
CHAT = "agent:main:local:dm:resume-replay-session"
BASE = 1_797_000_000.0


def _stub_leaf(self, chunk, focus_topic=None, deadline=None):
    tokens = sum(len(str(m.get("content") or "")) for m in chunk) // 4
    return list(chunk), tokens, "LEAF stub summary", 1, 1


def _config(tmp_path, **overrides):
    options = dict(
        database_path=str(tmp_path / "lcm.db"),
        large_output_externalization_path=str(tmp_path / "home" / "externalized"),
        context_threshold=0.05,
        fresh_tail_count=6,
        leaf_chunk_tokens=1500,
        dynamic_leaf_chunk_enabled=False,
    )
    options.update(overrides)
    return LCMConfig(**options)


def _engine(config, tmp_path, platform="desktop"):
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    engine._summarize_leaf_chunk_with_rescue = types.MethodType(_stub_leaf, engine)
    engine.update_model(
        model="claude-opus-4-1", context_length=200_000, provider="anthropic",
        base_url="", api_key="", api_mode="anthropic_messages",
    )
    engine.on_session_start(SID, conversation_id=CHAT, platform=platform)
    return engine


def _tool_turn(k: int, *, user: str | None = None, stamp: float | None = None, reply: str | None = None) -> list[dict]:
    body = "\n".join(f"TURN {k:02d} LINE {j:02d} " + "abcdefghij" * 9 for j in range(1, 41))
    turn = []
    if user is not None:
        turn.append({"role": "user", "content": user, "timestamp": stamp})
    turn += [
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": f"toolu_{k:04d}", "type": "function",
            "function": {"name": "terminal", "arguments": json.dumps({"command": f"step {k}"})},
        }]},
        {"role": "tool", "tool_call_id": f"toolu_{k:04d}", "content": body},
        {"role": "assistant", "content": reply or f"Done with step {k}."},
    ]
    return turn


def _keys(engine) -> list[tuple]:
    def calls(value):
        if not value:
            return ""
        if isinstance(value, str):
            value = json.loads(value)
        return json.dumps(value, sort_keys=True)

    return [
        (row["role"], row.get("tool_call_id") or "", calls(row.get("tool_calls")), row.get("content") or "")
        for row in engine._store.get_session_messages(SID, limit=100_000)
    ]


def _expected(messages: list[dict]) -> list[tuple]:
    return [
        (m["role"], m.get("tool_call_id") or "",
         json.dumps(m["tool_calls"], sort_keys=True) if m.get("tool_calls") else "", m.get("content") or "")
        for m in messages
    ]


def _host_view(messages: list[dict]) -> list[dict]:
    """What the gateway replays: user rows keep their stamp, others lose it."""
    view = []
    for msg in deepcopy(messages):
        if msg.get("role") != "user":
            msg.pop("timestamp", None)
        elif msg.get("timestamp") is None:
            msg.pop("timestamp", None)
        view.append(msg)
    return view


def _store_copy(engine, messages: list[dict]) -> None:
    """Append rows the way an older build re-appended a replay (or a live turn)."""
    engine._store.append_batch(SID, deepcopy(messages), conversation_id=CHAT, source="desktop")


def _compacted_chat(tmp_path, monkeypatch, **config):
    """A compacted chat. Returns (config, scaffold, tail) where tail is the durable fresh tail."""
    monkeypatch.setattr(escalation, "_call_llm_for_summary", lambda *a, **k: "CONDENSED stub")
    cfg = _config(tmp_path, **config)
    engine = _engine(cfg, tmp_path)
    messages = [{"role": "user", "content": "Start of the chat.", "timestamp": BASE}]
    for k in range(1, 9):
        messages += _tool_turn(k)
        engine.ingest(messages)
    before = list(messages)
    active = engine.compress(messages, current_tokens=50_000)
    assert engine._is_replayed_context_scaffold_message(active[0])
    engine.on_session_end(SID, before)
    engine.shutdown()
    return cfg, active[0], active[1:]


def _resume(cfg, tmp_path, replay: list[dict], platform="desktop") -> list[tuple]:
    engine = _engine(cfg, tmp_path, platform=platform)
    try:
        engine.ingest(deepcopy(replay))
        return _keys(engine)
    finally:
        engine.shutdown()


def _stored(cfg, tmp_path) -> list[tuple]:
    engine = _engine(cfg, tmp_path)
    try:
        return _keys(engine)
    finally:
        engine.shutdown()


def _with_earlier_bursts(cfg, tmp_path, tail, *, burst_live_stamps=True):
    """Store two earlier replay bursts the way pre-fix builds did, plus the live turns between them.

    Returns the full window the host replays next (without the scaffold).
    """
    n1 = [{"role": "user", "content": "First question after the restart.", "timestamp": BASE + 1000}]
    l1 = _tool_turn(21)
    n2 = [{"role": "user", "content": "Second question after another restart.", "timestamp": BASE + 2000}]
    l2 = _tool_turn(22)
    if burst_live_stamps:
        # Live replies carry a host stamp; the gateway strips it from later replays.
        l1[-1]["timestamp"] = BASE + 1010
        l2[-1]["timestamp"] = BASE + 2010
    engine = _engine(cfg, tmp_path)
    try:
        _store_copy(engine, _host_view(tail + n1))              # burst 1: tail again + new question
        _store_copy(engine, l1)                                 # live turn
        _store_copy(engine, _host_view(tail + n1 + l1 + n2))    # burst 2: grown window again
        _store_copy(engine, l2)                                 # live turn
    finally:
        engine.shutdown()
    return tail + n1 + l1 + n2 + l2


@pytest.mark.parametrize("gap_seconds", [150, 420, 49 * 3600], ids=["2.5-min", "7-min", "49-h"])
def test_resume_after_earlier_duplicate_bursts_appends_only_the_new_turn(tmp_path, monkeypatch, gap_seconds):
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _with_earlier_bursts(cfg, tmp_path, tail)
    engine = _engine(cfg, tmp_path)
    before = _keys(engine)
    engine.shutdown()

    # Hermes ingests after the turn completes, so a resume batch carries the
    # new request together with its reply.
    new_turn = _tool_turn(30, user="And one more thing.", stamp=BASE + 2010 + gap_seconds)
    monkeypatch.setattr("hermes_lcm.store.time.time", lambda: BASE + 2010 + gap_seconds)
    after = _resume(cfg, tmp_path, [scaffold, *_host_view(window), *new_turn])
    assert after[:len(before)] == before
    assert after[len(before):] == _expected(new_turn)

    # The next resume (another eviction a few minutes later) adds only its own turn.
    next_turn = _tool_turn(31, user="Next question.", stamp=BASE + 2400 + gap_seconds)
    again = _resume(cfg, tmp_path, [scaffold, *_host_view(window + new_turn), *next_turn])
    assert again == after + _expected(next_turn)


def test_unanswered_trailing_request_replayed_again_is_kept(tmp_path, monkeypatch):
    """A request without a reply cannot be told apart from the user sending it again (fork PR #19)."""
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _with_earlier_bursts(cfg, tmp_path, tail)
    pending = {"role": "user", "content": "Are you there?"}  # no host stamp to identify it
    first = _resume(cfg, tmp_path, [scaffold, *_host_view(window), pending])
    second = _resume(cfg, tmp_path, [scaffold, *_host_view(window), pending])
    assert second[:len(first)] == first
    assert second[len(first):] == [("user", "", "", "Are you there?")]
    assert first.count(("user", "", "", "Are you there?")) == 1


def test_unanswered_request_with_its_host_stamp_is_one_occurrence(tmp_path, monkeypatch):
    """Quickfire shape: the chat is evicted while the last request is still unanswered.

    The resumed replay carries the request with the same host message
    timestamp it was stored with, which identifies the occurrence.
    """
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _with_earlier_bursts(cfg, tmp_path, tail)
    pending = {"role": "user", "content": "Is that the same thing?", "timestamp": BASE + 3000}
    first = _resume(cfg, tmp_path, [scaffold, *_host_view(window), pending])
    second = _resume(cfg, tmp_path, [scaffold, *_host_view(window), pending])
    assert second == first
    reply = {"role": "assistant", "content": "Yes, same model."}
    third = _resume(cfg, tmp_path, [scaffold, *_host_view(window), pending, reply])
    assert third == first + [("assistant", "", "", "Yes, same model.")]


def test_resent_request_with_a_new_host_stamp_is_kept(tmp_path, monkeypatch):
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _with_earlier_bursts(cfg, tmp_path, tail)
    pending = {"role": "user", "content": "Is that the same thing?", "timestamp": BASE + 3000}
    first = _resume(cfg, tmp_path, [scaffold, *_host_view(window), pending])
    again = dict(pending, timestamp=BASE + 3200)
    second = _resume(cfg, tmp_path, [scaffold, *_host_view(window), pending, again])
    assert second == first + [("user", "", "", "Is that the same thing?")]

def test_repeated_resumes_with_scale_to_zero_never_duplicate(tmp_path, monkeypatch):
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _with_earlier_bursts(cfg, tmp_path, tail)
    engine = _engine(cfg, tmp_path)
    expected = _keys(engine)
    engine.shutdown()
    for k in range(3):  # three evictions, each followed by a new turn
        turn = _tool_turn(40 + k, user=f"Follow-up {k}", stamp=BASE + 5000 + 300 * k)
        window = window + turn
        after = _resume(cfg, tmp_path, [scaffold, *_host_view(window)])
        expected = expected + _expected(turn)
        assert after == expected


@pytest.mark.parametrize("stamped", [True, False], ids=["host-stamped", "unstamped"])
def test_repeated_genuine_user_turn_after_resume_is_kept(tmp_path, monkeypatch, stamped):
    """The risk that sank the #695 multiset carry: a new turn that repeats earlier text."""
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _with_earlier_bursts(cfg, tmp_path, tail)
    engine = _engine(cfg, tmp_path)
    before = _keys(engine)
    engine.shutdown()

    repeat = {"role": "user", "content": "Second question after another restart."}
    if stamped:
        repeat["timestamp"] = BASE + 9000
    reply = {"role": "assistant", "content": "Done with step 22."}  # same text as a stored reply
    after = _resume(cfg, tmp_path, [scaffold, *_host_view(window), repeat, reply])
    assert after[:len(before)] == before
    assert after[len(before):] == [
        ("user", "", "", "Second question after another restart."),
        ("assistant", "", "", "Done with step 22."),
    ]


@pytest.mark.parametrize("stamped", [False, True], ids=["unstamped", "host-stamped"])
def test_earlier_copy_with_a_different_result_is_not_credited(tmp_path, monkeypatch, stamped):
    """An earlier occurrence that differs inside its own span keeps the old fail-safe,
    unless the chosen window is identified by a request carrying its own host stamp."""
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    n1 = [{"role": "user", "content": "First question after the restart."}]
    if stamped:
        n1[0]["timestamp"] = BASE + 1000.123  # desktop hosts stamp with sub-second precision
    edited = deepcopy(tail)
    tool_rows = [i for i, m in enumerate(edited) if m["role"] == "tool"]
    edited[tool_rows[0]]["content"] = "a genuinely different result for the same call"
    engine = _engine(cfg, tmp_path)
    try:
        _store_copy(engine, _host_view(edited + n1))
        _store_copy(engine, _host_view(tail + n1))
        before = _keys(engine)
    finally:
        engine.shutdown()
    new_turn = {"role": "user", "content": "Is it fixed?", "timestamp": BASE + 3000}
    after = _resume(cfg, tmp_path, [scaffold, *_host_view(tail + n1), new_turn])
    assert after[:len(before)] == before
    added = after[len(before):]
    # Ambiguous alignment: storing a copy again is acceptable, losing the turn is not.
    assert added.count(("user", "", "", "Is it fixed?")) == 1
    assert added[-1] == ("user", "", "", "Is it fixed?")
    if stamped:
        assert added == [("user", "", "", "Is it fixed?")]  # identified: the replay is provably stored
    else:
        assert len(added) > 1  # the earlier, different occurrence vetoes crediting the replay


def test_earlier_restamped_copy_is_kept_while_the_identified_window_is_credited(tmp_path, monkeypatch):
    """Two whole-second requests in different seconds identify the window; the restamped earlier
    copy is a distinct occurrence and is left as stored, never used as evidence."""
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _with_earlier_bursts(cfg, tmp_path, tail)
    engine = _engine(cfg, tmp_path)
    try:
        # Restamp the user row of the first burst: a different occurrence of the same text.
        conn = engine._store._conn
        row = conn.execute(
            "SELECT store_id FROM messages WHERE session_id=? AND content=? ORDER BY store_id LIMIT 1",
            (SID, "First question after the restart."),
        ).fetchone()
        conn.execute("UPDATE messages SET observed_at=? WHERE store_id=?", (BASE + 1500, row[0]))
        conn.commit()
        before = _keys(engine)
    finally:
        engine.shutdown()
    new_turn = {"role": "user", "content": "Still there?", "timestamp": BASE + 4000}
    after = _resume(cfg, tmp_path, [scaffold, *_host_view(window), new_turn])
    assert after[:len(before)] == before
    assert after[len(before):].count(("user", "", "", "Still there?")) == 1
    # The chosen window still holds the request with its own host stamp, so the replay is
    # identified; the restamped earlier copy is a different occurrence and is never credited.
    assert after[len(before):] == [("user", "", "", "Still there?")]


def _pruned_stub(home, name: str, original: str, command: str) -> str:
    archive = home / "cache" / "pruned" / name
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text(original, encoding="utf-8")
    return (f"[terminal] ran `{command}` -> exit 0, 40 lines output"
            f" \u2014 full result: {archive}")


@pytest.mark.parametrize("archive", ["intact", "missing", "changed"])
def test_telegram_replay_with_host_pruned_tool_result(tmp_path, monkeypatch, archive):
    """Telegram resume: every row carries message_uid/_db_persisted, users keep their stamp,
    and host context pruning has replaced an old tool result with a stub naming its archive."""
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _with_earlier_bursts(cfg, tmp_path, tail)
    engine = _engine(cfg, tmp_path, platform="telegram")
    before = _keys(engine)
    engine.shutdown()

    replay = _host_view(window)
    for i, msg in enumerate(replay):
        msg.update(_db_persisted=True, message_uid=f"uid-{i:04d}")
    first_tool = next(i for i, m in enumerate(replay) if m["role"] == "tool")
    original = replay[first_tool]["content"]
    stub = _pruned_stub(tmp_path / "home", "session_x_terminal_0001.json",
                        original if archive != "changed" else original + "\nextra line", "step 1")
    if archive == "missing":
        (tmp_path / "home" / "cache" / "pruned" / "session_x_terminal_0001.json").unlink()
    replay[first_tool]["content"] = stub
    new_turn = {"role": "user", "content": "telegram follow-up", "timestamp": BASE + 7000,
                "_db_persisted": True, "message_uid": "uid-new"}
    after = _resume(cfg, tmp_path, [scaffold, *replay, new_turn], platform="telegram")
    assert after[:len(before)] == before
    added = after[len(before):]
    assert added.count(("user", "", "", "telegram follow-up")) == 1
    assert added[-1] == ("user", "", "", "telegram follow-up")
    if archive == "intact":
        assert added == [("user", "", "", "telegram follow-up")]
    else:
        assert len(added) > 1  # an unverifiable stub is never credited


def test_pruned_stub_outside_this_home_is_not_evidence(tmp_path, monkeypatch):
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _with_earlier_bursts(cfg, tmp_path, tail)
    engine = _engine(cfg, tmp_path)
    before = _keys(engine)
    engine.shutdown()
    replay = _host_view(window)
    first_tool = next(i for i, m in enumerate(replay) if m["role"] == "tool")
    # Same bytes, but archived under another home: proves nothing here.
    replay[first_tool]["content"] = _pruned_stub(
        tmp_path / "elsewhere", "session_x_terminal_0002.json", replay[first_tool]["content"], "step 1")
    new_turn = {"role": "user", "content": "foreign archive", "timestamp": BASE + 7000}
    after = _resume(cfg, tmp_path, [scaffold, *replay, new_turn])
    assert after[:len(before)] == before
    assert after[len(before):].count(("user", "", "", "foreign archive")) == 1
    assert len(after) - len(before) > 1  # a foreign archive proves nothing


def test_host_durable_parts_text_mirrors_the_host_projection():
    from hermes_lcm.reconcile import _host_durable_parts_text

    parts = [{"type": "text", "text": "Image loaded.\n\nQuestion: Read all scores."},
             {"type": "image_url", "image_url": {"url": "data:image/webp;base64,AAAA"}}]
    assert _host_durable_parts_text(json.dumps(parts)) == "Image loaded.\n\nQuestion: Read all scores.\n[screenshot]"
    low = [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "x", "detail": "low"}}]
    assert _host_durable_parts_text(json.dumps(low)) == "look\n[screenshot detail=low]"
    assert _host_durable_parts_text(json.dumps([{"type": "text", "text": "only text"}])) is None
    assert _host_durable_parts_text(json.dumps([{"type": "file", "file": {}}, {"type": "image"}])) is None
    assert _host_durable_parts_text("[not json") is None
    assert _host_durable_parts_text("plain text") is None


def _image_turn(k: int, question: str) -> list[dict]:
    parts = [{"type": "text", "text": f"Image loaded into your context.\n\nQuestion: {question}"},
             {"type": "image_url", "image_url": {"url": "data:image/webp;base64," + "QUFB" * 50}}]
    return [
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": f"call_img{k:04d}", "type": "function",
            "function": {"name": "vision_analyze", "arguments": json.dumps({"question": question})},
        }]},
        {"role": "tool", "tool_call_id": f"call_img{k:04d}", "content": json.dumps(parts)},
        {"role": "assistant", "content": f"Scores for image {k}."},
    ]


def _host_text_view(messages: list[dict]) -> list[dict]:
    """Host replay: multimodal tool results come back as the saved text projection."""
    view = _host_view(messages)
    for msg in view:
        content = msg.get("content")
        if msg.get("role") == "tool" and isinstance(content, str) and content.startswith("[{"):
            parts = json.loads(content)
            msg["content"] = "\n".join(p["text"] if p["type"] == "text" else "[screenshot]" for p in parts)
    return view


@pytest.mark.parametrize("answer", ["same", "different"])
def test_resume_with_image_tool_result_saved_as_text(tmp_path, monkeypatch, answer):
    """Quickfire shape: the live image result was stored as a parts list, the replay is its text."""
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _with_earlier_bursts(cfg, tmp_path, tail)
    image = _image_turn(1, "Read all scores.")
    engine = _engine(cfg, tmp_path)
    try:
        _store_copy(engine, image)  # live turn, stored with its image part
        before = _keys(engine)
    finally:
        engine.shutdown()
    replay = _host_text_view(window + image)
    if answer == "different":
        replay[-2]["content"] = replay[-2]["content"].replace("Read all scores.", "Read the totals.")
    new_turn = {"role": "user", "content": "And the next one?", "timestamp": BASE + 8000}
    after = _resume(cfg, tmp_path, [scaffold, *replay, new_turn])
    assert after[:len(before)] == before
    added = after[len(before):]
    if answer == "same":
        assert added == [("user", "", "", "And the next one?")]
    else:
        assert added[-1] == ("user", "", "", "And the next one?")
        assert len(added) > 1  # a different result is never credited


@pytest.mark.parametrize("copy_stamp", ["unstamped", "new-stamp"])
def test_mid_window_store_only_copy_is_stepped_over(tmp_path, monkeypatch, copy_stamp):
    """Quickfire shape: an older build re-appended the last turns in the middle of the window.

    The host history holds those rows once. An unstamped store-only copy is
    stepped over; a row with a different host stamp is a new occurrence and is
    never treated as a copy, so the replay is not credited past it.
    """
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _with_earlier_bursts(cfg, tmp_path, tail)
    asked = {"role": "user", "content": "Is it that far behind?", "timestamp": BASE + 2500}
    answer = _tool_turn(23)
    answer[-1]["timestamp"] = BASE + 2510
    later = {"role": "user", "content": "What about cost?", "timestamp": BASE + 2600}
    later_answer = _tool_turn(24)
    engine = _engine(cfg, tmp_path)
    try:
        _store_copy(engine, [asked, *answer])               # live turn
        copy = _host_view(answer)                           # older build re-appends it, unstamped
        if copy_stamp == "new-stamp":
            copy[-1]["timestamp"] = BASE + 2550
        _store_copy(engine, copy)
        _store_copy(engine, [later, *later_answer])         # next live turn
        before = _keys(engine)
    finally:
        engine.shutdown()
    new_turn = {"role": "user", "content": "Thanks, next.", "timestamp": BASE + 2700}
    replay = [scaffold, *_host_view(window + [asked, *answer, later, *later_answer]), new_turn]
    after = _resume(cfg, tmp_path, replay)
    assert after[:len(before)] == before
    added = after[len(before):]
    assert added[-1] == ("user", "", "", "Thanks, next.")
    if copy_stamp == "unstamped":
        assert added == [("user", "", "", "Thanks, next.")]
    else:
        assert len(added) > 1  # not credited past a distinct occurrence: kept, never dropped

def test_reused_per_turn_call_id_with_a_different_earlier_result_is_stored(tmp_path, monkeypatch):
    """Neon review: per-turn call IDs (terminal:0) recur. A genuinely new turn that matches the
    latest stored turn must still be stored when an earlier occurrence had a different result."""
    cfg = _config(tmp_path)
    monkeypatch.setattr(escalation, "_call_llm_for_summary", lambda *a, **k: "CONDENSED stub")
    engine = _engine(cfg, tmp_path)
    history = [{"role": "user", "content": "Start of the chat.", "timestamp": BASE}]
    for k in range(1, 9):
        history += _tool_turn(k)
        engine.ingest(history)
    active = engine.compress(list(history), current_tokens=50_000)
    scaffold = active[0]
    engine.on_session_end(SID, history)
    engine.shutdown()

    def turn(result, reply):
        return [
            {"role": "user", "content": "check"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "terminal:0", "type": "function",
                "function": {"name": "terminal", "arguments": json.dumps({"command": "status"})}}]},
            {"role": "tool", "tool_call_id": "terminal:0", "content": result},
            {"role": "assistant", "content": reply},
        ]
    t1, t2 = turn("FAIL " + "x" * 40, "Failed."), turn("OK " + "y" * 40, "Passed.")
    engine = _engine(cfg, tmp_path)
    try:
        _store_copy(engine, t1)
        _store_copy(engine, t2)
        before = _keys(engine)
    finally:
        engine.shutdown()
    t3 = turn("OK " + "y" * 40, "Passed.")  # a new turn identical to t2
    after = _resume(cfg, tmp_path, [scaffold, *t3])
    assert after[:len(before)] == before
    assert after[len(before):] == _expected(t3)


def test_repeated_same_second_request_after_stored_copy_is_kept(tmp_path, monkeypatch):
    """Neon review: the store ends with a pre-fix copy of an unanswered request; the user then
    sends the same text again in the same second (1 s host resolution). It must be stored."""
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _with_earlier_bursts(cfg, tmp_path, tail)
    ping = {"role": "user", "content": "ping ping ping ping ping", "timestamp": BASE + 3000}
    engine = _engine(cfg, tmp_path)
    try:
        _store_copy(engine, [ping, ping])
        before = _keys(engine)
    finally:
        engine.shutdown()
    again = dict(ping, message_uid="uid-2", _db_persisted=True)
    after = _resume(cfg, tmp_path, [scaffold, *_host_view(window), dict(ping), again])
    assert after[:len(before)] == before
    added = after[len(before):]
    # Ambiguous: an extra copy is acceptable, dropping the second send is not.
    assert added and set(added) == {("user", "", "", "ping ping ping ping ping")}


def test_repeated_request_text_inside_the_run_is_kept(tmp_path, monkeypatch):
    """A trailing stamped request whose text repeats an earlier request is never credited."""
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _with_earlier_bursts(cfg, tmp_path, tail)
    asked = {"role": "user", "content": "check again please", "timestamp": BASE + 2500}
    reply = {"role": "assistant", "content": "Checked, all good.", "timestamp": BASE + 2510}
    later = {"role": "user", "content": "check again please", "timestamp": BASE + 2600}
    engine = _engine(cfg, tmp_path)
    try:
        _store_copy(engine, [asked, reply, later])
        before = _keys(engine)
    finally:
        engine.shutdown()
    after = _resume(cfg, tmp_path, [scaffold, *_host_view(window + [asked, reply]), dict(later)])
    assert after[:len(before)] == before
    assert after[len(before):] == [("user", "", "", "check again please")]


def test_store_only_copy_rules_for_user_rows():
    """A stamped user row is never matched by an unstamped one, and only an equal stamp is a copy."""
    from hermes_lcm.reconcile import ReconcileMixin, _ReplayKey

    class Probe(ReconcileMixin):
        _session_id = SID
        _hermes_home = None
        _config = types.SimpleNamespace()

    probe = Probe()

    def key(role, content, stamp=None):
        return _ReplayKey(role, content, None, "", None, stamp)

    asked = key("user", "same words here", 100.0)
    reply = key("assistant", "an answer")
    nxt = key("user", "next", 300.0)
    # unstamped user copy of a stamped request: a distinct occurrence
    assert probe._store_only_replay_copy([asked, reply, key("user", "same words here"), reply, nxt], 0, 2) == 0
    # same-stamp user copy plus unstamped assistant copy: an older build's literal copy
    assert probe._store_only_replay_copy([asked, reply, asked, reply, nxt], 0, 2) == 2
    # a different stamp is a new occurrence
    assert probe._store_only_replay_copy([asked, reply, key("user", "same words here", 200.0), reply, nxt], 0, 2) == 0
    # a stamped assistant row is never part of a copy
    assert probe._store_only_replay_copy([asked, reply, asked, key("assistant", "an answer", 150.0), nxt], 0, 2) == 0


def test_whole_second_stamp_collision_does_not_identify_the_window(tmp_path, monkeypatch):
    """Neon review round 2: Telegram stamps whole seconds, so a genuinely new turn can carry the
    same (text, second) as a stored one. One such request must not override an earlier
    occurrence of the reused call id with a different result."""
    cfg = _config(tmp_path)
    monkeypatch.setattr(escalation, "_call_llm_for_summary", lambda *a, **k: "CONDENSED stub")
    engine = _engine(cfg, tmp_path)
    history = [{"role": "user", "content": "Start of the chat.", "timestamp": BASE}]
    for k in range(1, 9):
        history += _tool_turn(k)
        engine.ingest(history)
    scaffold = engine.compress(list(history), current_tokens=50_000)[0]
    engine.on_session_end(SID, history)
    engine.shutdown()

    def turn(stamp, result, reply):
        return [
            {"role": "user", "content": "check", "timestamp": stamp},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "terminal:0", "type": "function",
                "function": {"name": "terminal", "arguments": json.dumps({"command": "status"})}}]},
            {"role": "tool", "tool_call_id": "terminal:0", "content": result},
            {"role": "assistant", "content": reply},
        ]
    t1 = turn(BASE + 1000, "FAIL " + "x" * 40, "Failed.")
    t2 = turn(BASE + 1001, "OK " + "y" * 40, "Passed.")
    engine = _engine(cfg, tmp_path, platform="telegram")
    try:
        _store_copy(engine, t1)
        _store_copy(engine, t2)
        before = _keys(engine)
    finally:
        engine.shutdown()
    t3 = turn(BASE + 1001, "OK " + "y" * 40, "Passed.")  # same second, genuinely new
    after = _resume(cfg, tmp_path, [scaffold, *_host_view(t3)], platform="telegram")
    assert after[:len(before)] == before
    assert after[len(before):] == _expected(t3)


def test_store_only_copy_with_an_unkeyable_original_row_is_not_a_copy():
    """Neon review round 2: an unkeyable (None) row in the original span must fail closed, not crash."""
    from hermes_lcm.reconcile import ReconcileMixin, _ReplayKey

    class Probe(ReconcileMixin):
        _session_id = SID
        _hermes_home = None
        _config = types.SimpleNamespace()

    probe = Probe()
    a = _ReplayKey("assistant", "Done.", None, "", None, None)
    u = _ReplayKey("user", "next", None, "", None, 300.0)
    assert probe._store_only_replay_copy([a, None, a, u, u], 0, 2) == 0
    assert probe._compatible_replay_window([a, None], [a, None]) is False


def test_trailing_whole_second_request_does_not_bypass_the_earlier_anchor_check(tmp_path, monkeypatch):
    """Neon review round 2: a credited trailing request with a whole-second stamp must not
    turn an ambiguous window (reused call id, different earlier result) into an identified one."""
    cfg = _config(tmp_path)
    monkeypatch.setattr(escalation, "_call_llm_for_summary", lambda *a, **k: "CONDENSED stub")
    engine = _engine(cfg, tmp_path)
    history = [{"role": "user", "content": "Start of the chat.", "timestamp": BASE}]
    for k in range(1, 9):
        history += _tool_turn(k)
        engine.ingest(history)
    scaffold = engine.compress(list(history), current_tokens=50_000)[0]
    engine.on_session_end(SID, history)
    engine.shutdown()

    def turn(result, reply):
        return [
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "terminal:0", "type": "function",
                "function": {"name": "terminal", "arguments": json.dumps({"command": "status"})}}]},
            {"role": "tool", "tool_call_id": "terminal:0", "content": result},
            {"role": "assistant", "content": reply},
        ]
    still = {"role": "user", "content": "still there?", "timestamp": BASE + 3000}
    engine = _engine(cfg, tmp_path, platform="telegram")
    try:
        _store_copy(engine, turn("FAIL " + "x" * 40, "Failed."))
        _store_copy(engine, turn("OK " + "y" * 40, "Passed."))
        _store_copy(engine, [still])
        before = _keys(engine)
    finally:
        engine.shutdown()
    t3 = turn("OK " + "y" * 40, "Passed.")
    again = dict(still, message_uid="uid-2", _db_persisted=True)
    after = _resume(cfg, tmp_path, [scaffold, *t3, again], platform="telegram")
    assert after[:len(before)] == before
    assert len(after) - len(before) == len(t3) + 1  # ambiguous: everything is stored again


def test_earlier_copy_with_a_conflicting_host_stamp_rejects_an_unidentified_replay(tmp_path, monkeypatch):
    """One whole-second request cannot identify the window, so an earlier copy whose request
    carries a different host stamp vetoes crediting the replay (Neon review round 3)."""
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    n1 = [{"role": "user", "content": "First question after the restart.", "timestamp": BASE + 1000}]
    engine = _engine(cfg, tmp_path, platform="telegram")
    try:
        _store_copy(engine, _host_view(tail + [dict(n1[0], timestamp=BASE + 900)]))  # restamped earlier copy
        _store_copy(engine, _host_view(tail + n1))
        before = _keys(engine)
    finally:
        engine.shutdown()
    new_turn = {"role": "user", "content": "Still there?", "timestamp": BASE + 4000}
    after = _resume(cfg, tmp_path, [scaffold, *_host_view(tail + n1), new_turn], platform="telegram")
    assert after[:len(before)] == before
    added = after[len(before):]
    assert added[-1] == ("user", "", "", "Still there?")
    assert len(added) > 1


def _long_window(cfg, tmp_path, tail, rows: int) -> list[dict]:
    """Store one earlier burst of a long window and return the ``rows`` messages the host replays.

    The store ends up as: tail, live turns, the whole window again (an older
    build's copy), one more live turn.
    """
    window = list(tail)
    window.append({"role": "user", "content": "Start the long job.", "timestamp": BASE + 1000.5})
    last = [{"role": "user", "content": "And the last check?", "timestamp": BASE + 9000}, *_tool_turn(9000)]
    k = 100
    while len(window) + len(last) + 3 <= rows:
        window += _tool_turn(k, reply=f"Long job step {k} is done.")
        k += 1
    for extra in range(rows - len(window) - len(last)):
        window.append({"role": "user", "content": f"Side note {extra}.", "timestamp": BASE + 5000 + extra})
    engine = _engine(cfg, tmp_path)
    try:
        _store_copy(engine, _host_view(window[len(tail):]))
        _store_copy(engine, _host_view(window))
        _store_copy(engine, last)
    finally:
        engine.shutdown()
    window += last
    assert len(window) == rows
    return window


@pytest.mark.parametrize("rows", [510, 511, 512, 700, 1500])
def test_long_replay_after_an_earlier_burst_appends_only_the_new_turn(tmp_path, monkeypatch, rows):
    """Quickfire, Dec 22: 512 stored rows plus one new request were all appended again.

    The replay walk refused any batch over 512 messages, so a long chat fell
    back to being stored in full on every resume. With the scaffold and the new
    request, 510 stored rows is the last size that used to work.
    """
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _long_window(cfg, tmp_path, tail, rows)
    before = _stored(cfg, tmp_path)
    new = {"role": "user", "content": "Change the custom one too", "timestamp": BASE + 10_000}

    after = _resume(cfg, tmp_path, [scaffold, *_host_view(window), new])

    assert after[:len(before)] == before
    assert after[len(before):] == _expected([new])


def test_long_replay_keeps_an_edited_turn_and_everything_after_it(tmp_path, monkeypatch):
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _long_window(cfg, tmp_path, tail, 700)
    before = _stored(cfg, tmp_path)
    replay = _host_view(window)
    replay[-2] = {**replay[-2], "content": "A genuinely different result."}

    after = _resume(cfg, tmp_path, [scaffold, *replay])

    assert after[:len(before)] == before
    added = after[len(before):]
    # Everything up to the edited turn is credited; the edited group is kept whole.
    assert added == _expected(replay[-len(added):])
    assert len(added) == 6  # two unanswered notes, the last request, its call, result and reply


def test_long_replay_keeps_a_repeated_genuine_request(tmp_path, monkeypatch):
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _long_window(cfg, tmp_path, tail, 700)
    before = _stored(cfg, tmp_path)
    again = {"role": "user", "content": "And the last check?", "timestamp": BASE + 10_000}

    after = _resume(cfg, tmp_path, [scaffold, *_host_view(window), again])

    assert after[len(before):] == _expected([again])


def test_replay_longer_than_the_walk_maximum_is_never_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr("hermes_lcm.reconcile._ORDERED_REPLAY_MAX_ROWS", 600)
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _long_window(cfg, tmp_path, tail, 700)
    before = _stored(cfg, tmp_path)
    new = {"role": "user", "content": "Still here?", "timestamp": BASE + 10_000}

    after = _resume(cfg, tmp_path, [scaffold, *_host_view(window), new])

    assert after[:len(before)] == before
    assert after[len(before):] == _expected([*_host_view(window), new])  # declined, so stored in full


def _status_turn(result: str, reply: str, *, stamp=None, asked="check") -> list[dict]:
    user = {"role": "user", "content": asked}
    if stamp is not None:
        user["timestamp"] = stamp
    return [
        user,
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "terminal:0", "type": "function",
            "function": {"name": "terminal", "arguments": json.dumps({"command": "status"})}}]},
        {"role": "tool", "tool_call_id": "terminal:0", "content": result},
        {"role": "assistant", "content": reply},
    ]


def _store_after_compaction(cfg, tmp_path, *batches) -> list[tuple]:
    """Append ``batches`` as uncompacted rows and return everything stored."""
    engine = _engine(cfg, tmp_path)
    try:
        for batch in batches:
            _store_copy(engine, batch)
        return _keys(engine)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("stamp", [None, BASE + 2000], ids=["unstamped", "same-second"])
def test_conflicting_turn_outside_the_window_still_keeps_a_new_turn(tmp_path, monkeypatch, stamp):
    """Neon review of PR #21: the walk sees one candidate only because the read was cut off."""
    monkeypatch.setattr("hermes_lcm.reconcile._ORDERED_REPLAY_MIN_ROWS", 40)
    cfg, scaffold, _ = _compacted_chat(tmp_path, monkeypatch)
    filler = [m for k in range(200, 220) for m in _tool_turn(k)]
    before = _store_after_compaction(
        cfg, tmp_path,
        _status_turn("FAIL " + "x" * 40, "Failed.", stamp=stamp and BASE + 1000), filler,
        _status_turn("OK " + "y" * 40, "Passed.", stamp=stamp),
    )
    new = _status_turn("OK " + "y" * 40, "Passed.", stamp=stamp)

    after = _resume(cfg, tmp_path, [scaffold, *new], platform="telegram")

    assert after[:len(before)] == before
    assert after[len(before):] == _expected(new)


def test_old_turn_deep_in_a_long_window_does_not_swallow_a_new_turn(tmp_path, monkeypatch):
    """A wider read must not let an unidentified new turn match one far behind the durable end."""
    monkeypatch.setattr("hermes_lcm.reconcile._ORDERED_REPLAY_MIN_ROWS", 40)
    cfg, scaffold, _ = _compacted_chat(tmp_path, monkeypatch)
    before = _store_after_compaction(
        cfg, tmp_path, _status_turn("OK " + "y" * 40, "Passed."),
        [m for k in range(200, 230) for m in _tool_turn(k)],
    )
    new = _status_turn("OK " + "y" * 40, "Passed.") + [m for k in range(300, 330) for m in _tool_turn(k)]

    after = _resume(cfg, tmp_path, [scaffold, *new])

    assert after[:len(before)] == before
    assert after[len(before):] == _expected(new)


def test_identified_long_replay_is_credited_when_earlier_bursts_fall_off_the_window(tmp_path, monkeypatch):
    monkeypatch.setattr("hermes_lcm.reconcile._ORDERED_REPLAY_MAX_ROWS", 750)
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    window = _long_window(cfg, tmp_path, tail, 700)
    engine = _engine(cfg, tmp_path)
    _store_copy(engine, _host_view(window))  # one more complete burst: ~2100 uncompacted rows
    before = _keys(engine)
    engine.shutdown()
    new = {"role": "user", "content": "Next one", "timestamp": BASE + 10_000}

    after = _resume(cfg, tmp_path, [scaffold, *_host_view(window), new])

    assert after[len(before):] == _expected([new])


def test_identified_cut_off_window_before_a_partial_copy_is_credited(tmp_path, monkeypatch):
    """Quickfire shape: an older build's partial copy follows the matched rows, and the read is cut off."""
    monkeypatch.setattr("hermes_lcm.reconcile._ORDERED_REPLAY_MIN_ROWS", 60)
    cfg, scaffold, _ = _compacted_chat(tmp_path, monkeypatch)
    old = [m for k in range(200, 230) for m in _tool_turn(k)]
    window = [m for k in range(300, 306) for m in _tool_turn(k, user=f"Request {k}", stamp=BASE + k + 0.5)]
    partial = _host_view(window[5:7])  # a later call and its result, without the reply
    before = _store_after_compaction(cfg, tmp_path, old, window, partial)
    new = {"role": "user", "content": "Next one", "timestamp": BASE + 10_000}

    after = _resume(cfg, tmp_path, [scaffold, *_host_view(window), new])

    assert after[:len(before)] == before
    assert after[len(before):] == _expected([new])


def test_store_only_copy_longer_than_512_rows_is_stepped_over(tmp_path, monkeypatch):
    cfg, scaffold, tail = _compacted_chat(tmp_path, monkeypatch)
    asked = {"role": "user", "content": "Start the long job.", "timestamp": BASE + 1000}
    job = [m for k in range(100, 300) for m in _tool_turn(k)]
    last = _tool_turn(400, user="And now?", stamp=BASE + 9000)
    before = _store_after_compaction(cfg, tmp_path, [asked, *job], _host_view(job), last)
    new = {"role": "user", "content": "Next one", "timestamp": BASE + 10_000}

    after = _resume(cfg, tmp_path, [scaffold, *_host_view([*tail, asked, *job, *last]), new])

    assert len(job) == 600
    assert after[len(before):] == _expected([new])


def _uncompacted(tmp_path, *batches):
    cfg = _config(tmp_path, context_threshold=0.9)
    return cfg, _store_after_compaction(cfg, tmp_path, *batches)


def test_uncompacted_long_replay_appends_only_the_new_turn(tmp_path):
    history = [{"role": "user", "content": "Start.", "timestamp": BASE + 0.5}]
    history += [m for k in range(1, 251) for m in _tool_turn(k)]
    cfg, before = _uncompacted(tmp_path, history)
    new = {"role": "user", "content": "Next one", "timestamp": BASE + 10_000}

    after = _resume(cfg, tmp_path, [*_host_view(history), new])

    assert after[len(before):] == _expected([new])


def test_skipped_copy_is_not_credited_at_the_cut_off_end_of_a_head_read(tmp_path, monkeypatch):
    """The last row read is not the end of the session, so it cannot confirm a skipped copy."""
    start = [{"role": "user", "content": "Start.", "timestamp": BASE + 0.5}, *_tool_turn(1)]
    repeated = _tool_turn(2)
    shared = _tool_turn(3)
    stored_only = [m for k in range(10, 15) for m in _tool_turn(k)]
    cfg, before = _uncompacted(tmp_path, start, repeated, _host_view(repeated), shared, stored_only)
    limit = len(start) + 2 * len(repeated) + len(shared)
    monkeypatch.setattr("hermes_lcm.reconcile._ORDERED_REPLAY_MIN_ROWS", limit)
    monkeypatch.setattr("hermes_lcm.reconcile._ORDERED_REPLAY_MAX_ROWS", limit)
    new = _tool_turn(3) + [{"role": "user", "content": "Other branch.", "timestamp": BASE + 10_000}]

    after = _resume(cfg, tmp_path, [*_host_view(start + repeated), *new])

    assert after[:len(before)] == before
    assert after[-len(new):] == _expected(new)


def test_store_only_copy_scan_is_bounded_and_fails_closed():
    from hermes_lcm import reconcile

    class Probe(reconcile.ReconcileMixin):
        _session_id = SID
        _hermes_home = None
        _config = types.SimpleNamespace()

    def key(content):
        return reconcile._ReplayKey("assistant", content, None, "", None, None)

    # A period-1 run with one odd row before it: every length is a candidate and every one fails late.
    stored = [key("poll")] * 4000 + [key("odd")] + [key("poll")] * 4000 + [key("next")]
    probe = Probe()
    probe._replay_scan_budget = 100_000
    assert probe._store_only_replay_copy(stored, 0, 4001) == 0
    assert probe._replay_scan_budget <= 0
    # Once spent, even a real copy is not credited: its rows are stored again instead.
    assert probe._store_only_replay_copy([key("a"), key("b"), key("a"), key("b"), key("c")], 0, 2) == 0


def test_each_externalized_payload_is_opened_once_per_resume(tmp_path, monkeypatch):
    from hermes_lcm import reconcile

    class Probe(reconcile.ReconcileMixin):
        _session_id = SID
        _hermes_home = str(tmp_path)
        _config = types.SimpleNamespace()

    opened = []
    monkeypatch.setattr(reconcile, "is_externalized_placeholder", lambda value: str(value).startswith("[ref"))
    monkeypatch.setattr(reconcile, "verified_externalized_replay_content",
                        lambda marker, **_: opened.append(marker) or "original")
    head = reconcile._ReplayKey("user", "[ref 1]", None, "", None, None)
    stored = [reconcile._ReplayKey("user", f"text {i}", None, "", None, None) for i in range(500)]
    probe = Probe()
    probe._replay_payload_cache = {}
    assert probe._store_only_replay_copy([*stored, head, *stored], 0, 500) == 0
    assert opened == ["[ref 1]"]
