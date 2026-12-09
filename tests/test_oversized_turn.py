"""Split-input guard: a newest user turn that cannot fit the provider budget.

Finding 8 (Neon review of 2f98be6, verified PARTIAL in t_015f609c): the fresh
tail always keeps the newest turn, so a single user message larger than the
window used to come back from compress() unchanged and over budget. The guard
raises OversizedTurnError instead, never truncates the text, and leaves backlog
compaction alone.

Budgets below are derived from the active token counter rather than
hard-coded, so the boundary cases hold with tiktoken and with the
char-estimate fallback that CI uses.
"""

import copy
import re

import pytest

from hermes_lcm import escalation, message_patterns
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.externalize import load_externalized_payload
from hermes_lcm.ingest_protection import extract_all_externalized_payload_refs
from hermes_lcm.oversized_turn import (
    OVERSIZED_TURN_ERROR_CODE,
    OVERSIZED_TURN_MIN_MARGIN_TOKENS,
    OversizedTurnError,
    default_anchor_count,
    find_oversized_newest_turn,
    oversized_turn_margin,
    oversized_turn_provider_budget,
)
from hermes_lcm.tokens import count_message_tokens, count_messages_tokens

SYSTEM = {"role": "system", "content": "System instruction"}


@pytest.fixture
def make_engine(tmp_path):
    engines = []

    def make(*, context_length, **settings):
        settings.setdefault("context_threshold", 0.85)
        settings.setdefault("fresh_tail_count", 32)
        settings.setdefault("fresh_tail_max_tokens", 60_000)
        engine = LCMEngine(
            config=LCMConfig(
                database_path=str(tmp_path / f"oversized-{len(engines)}.db"), **settings
            ),
            hermes_home=str(tmp_path),
        )
        engines.append(engine)
        engine.on_session_start("oversized", platform="cli", context_length=context_length)
        return engine

    yield make
    for engine in engines:
        engine.shutdown()


class _StdlibTimeoutPattern:
    """``regex``-shaped pattern over stdlib ``re``; the optional ``regex`` package is not in CI."""

    def __init__(self, pattern):
        self._compiled = re.compile(pattern)

    def search(self, text, *, timeout=None):
        return self._compiled.search(text)


class _StdlibRegexEngine:
    error = re.error

    @staticmethod
    def compile(pattern):
        return _StdlibTimeoutPattern(pattern)


@pytest.fixture
def ignore_patterns_enabled(monkeypatch):
    monkeypatch.setattr(message_patterns, "_regex_engine", _StdlibRegexEngine)


@pytest.fixture
def cheap_summaries(monkeypatch):
    monkeypatch.setattr(
        escalation, "_invoke_summary_llm_chain", lambda *a, **kw: "Short summary."
    )


def _user(text):
    return {"role": "user", "content": text}


def _context_for(newest, *, overhead_tokens, margin, delta):
    """Context length whose budget is ``newest + overhead - delta`` tokens."""
    return count_message_tokens(newest) + overhead_tokens + margin - delta


def _stored_text(engine, store_id):
    rows = {row["store_id"]: row for row in engine._store.get_session_messages("oversized")}
    content = rows[store_id]["content"]
    refs = extract_all_externalized_payload_refs(content)
    if not refs:
        return content
    payload = load_externalized_payload(
        refs[0], config=engine._config, hermes_home=engine._hermes_home
    )
    return payload["content"]


@pytest.mark.parametrize(
    "reserve", [0, 20_000], ids=["no-reserve", "with-reserve"]
)
def test_newest_turn_exactly_at_budget_is_sent(make_engine, reserve):
    newest = _user("word " * 60_000)
    margin = max(reserve, OVERSIZED_TURN_MIN_MARGIN_TOKENS)
    overhead = count_message_tokens(SYSTEM)
    context_length = _context_for(newest, overhead_tokens=overhead, margin=margin, delta=0)
    engine = make_engine(context_length=context_length, reserve_tokens_floor=reserve)
    messages = [SYSTEM, newest]
    snapshot = copy.deepcopy(messages)

    result = engine.compress(messages, current_tokens=count_messages_tokens(messages))

    assert newest in result
    assert messages == snapshot
    assert engine.last_compression_status != "input_too_large"
    assert engine.get_status()["oversized_turn"] is None


@pytest.mark.parametrize(
    "reserve", [0, 20_000], ids=["no-reserve", "with-reserve"]
)
def test_newest_turn_one_token_over_budget_raises(make_engine, reserve):
    newest = _user("word " * 60_000)
    margin = max(reserve, OVERSIZED_TURN_MIN_MARGIN_TOKENS)
    overhead = count_message_tokens(SYSTEM)
    context_length = _context_for(newest, overhead_tokens=overhead, margin=margin, delta=1)
    engine = make_engine(context_length=context_length, reserve_tokens_floor=reserve)
    messages = [SYSTEM, newest]
    snapshot = copy.deepcopy(messages)

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=count_messages_tokens(messages))

    error = caught.value
    assert error.code == OVERSIZED_TURN_ERROR_CODE
    assert error.overage_tokens == 1
    assert error.provider_budget == context_length - margin
    assert error.reserve_tokens == margin
    assert str(error) == (
        "Your message is too big for this chat (1 tokens over). "
        "Split it into parts or send it as a file."
    )
    assert messages == snapshot and messages[-1] is newest
    assert engine.last_compression_status == "input_too_large"
    status = engine.get_status()
    assert status["overflow_recovery_failed"] is True
    assert status["oversized_turn"] == error.to_dict()


def test_reserve_above_minimum_margin_widens_the_margin(make_engine):
    newest = _user("word " * 60_000)
    overhead = count_message_tokens(SYSTEM)
    # Fits with the 16K minimum margin, but not with a 20K reserve.
    context_length = _context_for(
        newest, overhead_tokens=overhead, margin=OVERSIZED_TURN_MIN_MARGIN_TOKENS, delta=0
    )
    roomy = make_engine(context_length=context_length, reserve_tokens_floor=0)
    tight = make_engine(context_length=context_length, reserve_tokens_floor=20_000)
    messages = [SYSTEM, newest]

    roomy.compress(list(messages), current_tokens=count_messages_tokens(messages))
    with pytest.raises(OversizedTurnError) as caught:
        tight.compress(list(messages), current_tokens=count_messages_tokens(messages))
    assert caught.value.reserve_tokens == 20_000
    assert caught.value.overage_tokens == 20_000 - OVERSIZED_TURN_MIN_MARGIN_TOKENS


def test_host_overhead_alone_can_push_a_fitting_turn_over(make_engine):
    """System prompt and tool schemas the host counted travel with the turn."""
    newest = _user("word " * 60_000)
    listed = count_message_tokens(SYSTEM)
    context_length = _context_for(
        newest, overhead_tokens=listed, margin=OVERSIZED_TURN_MIN_MARGIN_TOKENS, delta=0
    )
    engine = make_engine(context_length=context_length)
    messages = [SYSTEM, newest]
    host_extra = 5_000  # e.g. tool schemas the plugin never sees

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=count_messages_tokens(messages) + host_extra)
    assert caught.value.overhead_tokens == listed + host_extra
    assert caught.value.overage_tokens == host_extra
    assert caught.value.overhead_known is True


def test_oversized_turn_with_backlog_raises_and_keeps_every_row(
    make_engine, cheap_summaries
):
    backlog = [
        _user(f"Turn {i}." + " red" * 5_000) for i in range(6)
    ]
    newest = _user("Please read this whole log:\n" + "line of log text\n" * 40_000)
    messages = [SYSTEM, *backlog, newest]
    snapshot = copy.deepcopy(messages)
    context_length = 100_000
    assert count_message_tokens(newest) > context_length
    engine = make_engine(
        context_length=context_length,
        leaf_chunk_tokens=5_000,
        large_output_externalization_enabled=True,
        large_output_externalization_threshold_chars=40_000,
    )

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=count_messages_tokens(messages))

    error = caught.value
    assert error.message_index == len(messages) - 1
    assert messages == snapshot
    # Backlog never counts as overhead: it could be compacted away.
    assert error.overhead_tokens == count_message_tokens(SYSTEM)
    # Every row, including the oversized one, is stored; the newest text is
    # recoverable byte-exact (here through its externalized payload).
    assert engine._store.get_session_count("oversized") == len(messages)
    assert error.store_id is not None
    assert _stored_text(engine, error.store_id) == newest["content"]


def test_oversized_turn_raw_row_is_byte_exact_without_externalization(make_engine):
    newest = _user("ünïcode and emoji \U0001f600 " * 20_000)
    engine = make_engine(context_length=64_000)
    messages = [SYSTEM, newest]

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=count_messages_tokens(messages))

    assert _stored_text(engine, caught.value.store_id) == newest["content"]


def test_preflight_asks_for_compress_without_raising(make_engine):
    """The host swallows preflight exceptions, so the error must come from compress()."""
    engine = make_engine(context_length=64_000)  # no reserve, no assembly cap
    messages = [SYSTEM, _user("word " * 80_000)]

    assert engine.should_compress_preflight(messages) is True


def test_newest_turn_followed_by_a_reply_is_history_not_input(make_engine, cheap_summaries):
    engine = make_engine(context_length=64_000)
    messages = [SYSTEM, _user("word " * 80_000), {"role": "assistant", "content": "Done."}]

    result = engine.compress(messages, current_tokens=count_messages_tokens(messages))

    assert isinstance(result, list)
    assert engine.last_compression_status != "input_too_large"


def test_status_clears_after_a_later_turn_fits(make_engine):
    engine = make_engine(context_length=64_000)
    with pytest.raises(OversizedTurnError):
        engine.compress([SYSTEM, _user("word " * 80_000)])
    assert engine.get_status()["oversized_turn"] is not None

    small = [SYSTEM, _user("hello")]
    engine.compress(small, current_tokens=count_messages_tokens(small))

    status = engine.get_status()
    assert status["oversized_turn"] is None
    assert status["overflow_recovery_failed"] is False


def test_unknown_overhead_is_flagged():
    newest = _user("word " * 80_000)
    error = find_oversized_newest_turn(
        [SYSTEM, newest],
        current_tokens=None,
        context_length=64_000,
        reserve_tokens_floor=0,
        tokenizer="estimate",
    )
    assert error is not None
    assert error.overhead_known is False
    assert error.overhead_tokens == count_message_tokens(SYSTEM)


def test_minimum_margin_is_16k_for_real_windows_and_capped_for_toy_ones():
    assert oversized_turn_margin(0, 64_000) == 16_000
    assert oversized_turn_margin(0, 500_000) == 16_000
    assert oversized_turn_margin(20_000, 500_000) == 20_000
    assert oversized_turn_margin(0, 1_000) == 250
    # A reserve that swallows the whole window is ignored, as the assembly cap does.
    assert oversized_turn_margin(2_000, 1_000) == 250


def test_budget_is_the_provider_window_not_the_assembly_target(make_engine):
    """max_assembly_tokens is a soft target; a turn the provider accepts is sent."""
    assert oversized_turn_provider_budget(
        context_length=500_000, reserve_tokens_floor=0
    ) == 500_000 - OVERSIZED_TURN_MIN_MARGIN_TOKENS
    assert oversized_turn_provider_budget(context_length=0, reserve_tokens_floor=0) is None

    engine = make_engine(context_length=200_000, max_assembly_tokens=1_000)
    messages = [SYSTEM, _user("word " * 5_000)]
    result = engine.compress(messages, current_tokens=count_messages_tokens(messages))
    assert messages[-1] in result
    assert engine.last_compression_status != "input_too_large"


def test_multi_turn_backlog_still_compacts_under_60k_tail(make_engine, cheap_summaries):
    """Regression: the guard must not touch normal backlog compaction.

    The newest turn here is large (40K tokens) but fits, so compress() runs
    the usual leaf pass and the result lands under the window.
    """
    context_length = 500_000
    engine = make_engine(
        context_length=context_length,
        fresh_tail_max_tokens=60_000,
        leaf_chunk_tokens=20_000,
        dynamic_leaf_chunk_enabled=True,
        dynamic_leaf_chunk_max=40_000,
        large_output_externalization_enabled=True,
        large_output_externalization_threshold_chars=40_000,
    )
    backlog = [_user(f"Turn {i}." + " red" * 20_000) for i in range(26)]
    newest = _user("Latest." + " blue" * 40_000)
    messages = [SYSTEM, *backlog, newest]
    input_tokens = count_messages_tokens(messages)
    assert input_tokens > context_length

    result = engine.compress(messages, current_tokens=input_tokens)

    assert count_messages_tokens(result) <= context_length
    assert count_messages_tokens(result) < input_tokens
    assert newest in result
    assert engine.last_compression_status != "input_too_large"
    assert engine.get_status()["oversized_turn"] is None


def test_next_turn_after_a_refused_turn_compacts_the_big_message(make_engine, cheap_summaries):
    """The gateway keeps the refused message in the transcript; the next turn must still run."""
    context_length = 200_000
    engine = make_engine(context_length=context_length, leaf_chunk_tokens=20_000)
    big = _user("word " * 250_000)
    with pytest.raises(OversizedTurnError):
        engine.compress([SYSTEM, big])

    follow_up = [
        SYSTEM,
        big,
        {"role": "assistant", "content": "This turn did not complete."},
        _user("Here is the short version instead."),
    ]
    result = engine.compress(follow_up, current_tokens=count_messages_tokens(follow_up))

    assert engine.last_compression_status != "input_too_large"
    assert follow_up[-1] in result
    assert big not in result
    assert count_messages_tokens(result) <= context_length


@pytest.mark.parametrize("ignored_role", ["system", "user"])
def test_ingest_cleanup_that_makes_the_request_fit_is_not_refused(
    make_engine, ignore_patterns_enabled, ignored_role
):
    """Size what will be sent: an ignored notice is replaced by a small placeholder."""
    engine = make_engine(
        context_length=64_000, ignore_message_patterns=["^Cronjob Response:"]
    )
    notice = {"role": ignored_role, "content": "Cronjob Response: " + "word " * 100_000}
    messages = [SYSTEM, notice, _user("hello")]
    if ignored_role == "user":
        # A big ignored user notice as the newest message.
        messages = [SYSTEM, _user("hello"), notice]
    assert count_messages_tokens(messages) > 64_000

    result = engine.compress(messages, current_tokens=count_messages_tokens(messages))

    assert engine.last_compression_status != "input_too_large"
    assert count_messages_tokens(result) < 64_000


def test_host_gap_is_measured_against_the_list_the_host_counted(make_engine, ignore_patterns_enabled):
    """Content removed by cleanup must not come back as host overhead."""
    engine = make_engine(
        context_length=64_000, ignore_message_patterns=["^Cronjob Response:"]
    )
    notice = {"role": "system", "content": "Cronjob Response: " + "word " * 100_000}
    messages = [SYSTEM, notice, _user("hello")]
    host_extra = 3_000

    engine.compress(messages, current_tokens=count_messages_tokens(messages) + host_extra)

    assert engine.last_compression_status != "input_too_large"


def test_preflight_probe_sizes_the_replay_view(make_engine, ignore_patterns_enabled):
    """The preflight probe must not force compress() for a turn that cleanup shrinks.

    (Preflight may still request a cleanup-only compress() for its own reasons;
    that path is unchanged and does not raise, see the compress() test above.)
    """
    engine = make_engine(
        context_length=64_000, ignore_message_patterns=["^Cronjob Response:"]
    )
    notice = {"role": "user", "content": "Cronjob Response: " + "word " * 100_000}
    messages = [SYSTEM, _user("hello"), notice]
    engine._ingest_messages(messages)

    assert engine._preflight_sees_oversized_newest_turn(messages) is False
    assert engine._preflight_sees_oversized_newest_turn([SYSTEM, _user("word " * 100_000)])


def test_later_system_notices_are_history_not_overhead(make_engine, cheap_summaries):
    """Only the leading system prompt is a permanent anchor; later notices compact."""
    engine = make_engine(context_length=64_000, leaf_chunk_tokens=5_000)
    old_notice = {"role": "system", "content": "Background job finished:\n" + "log line\n" * 60_000}
    messages = [SYSTEM, _user("start"), old_notice, _user("hello")]
    assert count_messages_tokens(messages) > 64_000

    result = engine.compress(messages, current_tokens=count_messages_tokens(messages))

    assert engine.last_compression_status != "input_too_large"
    assert messages[-1] in result
    assert find_oversized_newest_turn(
        messages,
        current_tokens=None,
        context_length=64_000,
        reserve_tokens_floor=0,
        tokenizer="estimate",
    ) is None


def test_leading_developer_message_is_history_not_overhead(make_engine, cheap_summaries):
    """The engine anchors only a leading system message; a developer message compacts."""
    engine = make_engine(context_length=64_000, leaf_chunk_tokens=5_000)
    developer = {"role": "developer", "content": "Rules:\n" + "rule line\n" * 60_000}
    messages = [developer, _user("hello")]
    assert count_messages_tokens(messages) > 64_000

    result = engine.compress(messages, current_tokens=count_messages_tokens(messages))

    assert engine.last_compression_status != "input_too_large"
    assert messages[-1] in result
    assert default_anchor_count(messages) == engine._leading_anchor_count(messages) == 0
    assert default_anchor_count([SYSTEM, _user("x")]) == engine._leading_anchor_count([SYSTEM, _user("x")]) == 1
