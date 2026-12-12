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
    oversized_turn_guard_state,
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


def _turn_of(tokens):
    """A user message that counts as exactly ``tokens`` with the active counter."""
    lo, hi = 0, tokens * 8
    while lo < hi:  # shortest "w w w ..." text that reaches the target
        mid = (lo + hi) // 2
        if count_message_tokens(_user("w " * mid)) >= tokens:
            hi = mid
        else:
            lo = mid + 1
    text = "w " * lo
    while count_message_tokens(_user(text)) > tokens:
        text = text[:-1]
    while count_message_tokens(_user(text)) < tokens:
        text += "w"
    assert count_message_tokens(_user(text)) == tokens
    return _user(text)


def _context_for(newest, *, overhead_tokens, margin, delta):
    """Context length whose budget is ``newest + overhead - delta`` tokens."""
    return count_message_tokens(newest) + overhead_tokens + margin - delta


def _prove_host_overhead(engine, overhead):
    """Show the engine a plain host estimate twice, as a real session does.

    A plain estimate leaves the same ``figure - estimate(messages)`` gap for
    every message list; seen for two lists in two usage epochs (a provider
    response with real usage in between), the gap is proven fixed overhead.
    Uses throwaway one-message lists the guard checks but never stores.
    """
    for text in ("first plain estimate", "second, longer plain estimate"):
        probe = [_user(text)]
        engine._oversized_newest_turn(probe, count_messages_tokens(probe) + overhead)
        engine.update_from_response({"prompt_tokens": 100, "completion_tokens": 1})
    assert engine._host_overhead_evidence.proven_tokens() == overhead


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
    _prove_host_overhead(engine, host_extra)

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


def test_margin_is_exactly_max_of_reserve_and_16k():
    """Decision comment 143: ``max(reserve_tokens_floor, 16000)``, no exceptions."""
    assert oversized_turn_margin(0) == 16_000
    assert oversized_turn_margin(8_000) == 16_000
    assert oversized_turn_margin(20_000) == 20_000
    assert oversized_turn_provider_budget(
        context_length=500_000, reserve_tokens_floor=0
    ) == 500_000 - OVERSIZED_TURN_MIN_MARGIN_TOKENS
    assert oversized_turn_provider_budget(context_length=0, reserve_tokens_floor=0) is None


def test_32k_window_gets_the_full_16k_margin(make_engine):
    """Quickfire P2-3: a 32,768 window keeps the recorded 16,768 budget, not 24,576."""
    engine = make_engine(context_length=32_768)
    newest = _turn_of(20_004)
    messages = [newest]
    assert 16_768 < count_messages_tokens(messages) <= 24_576

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=count_messages_tokens(messages))

    assert caught.value.provider_budget == 32_768 - 16_000 == 16_768
    assert caught.value.reserve_tokens == 16_000
    assert engine.get_status()["oversized_turn_guard"]["provider_budget"] == 16_768


@pytest.mark.parametrize(
    "context_length, reserve",
    [(16_000, 0), (12_000, 0), (64_000, 64_000), (64_000, 90_000)],
    ids=["window-equals-margin", "window-below-margin", "reserve-equals-window", "reserve-above-window"],
)
def test_no_budget_left_falls_back_to_the_physical_window(make_engine, caplog, context_length, reserve):
    """Quickfire round 2, P2-3: a known window with no budget left still refuses.

    The configuration is reported as invalid, and the guard compares against
    the whole window: equal fits, one token more raises.
    """
    engine = make_engine(context_length=context_length, reserve_tokens_floor=reserve)
    fits = _turn_of(context_length)
    over = _turn_of(context_length + 1)

    with caplog.at_level("WARNING"):
        engine.compress([fits], current_tokens=count_message_tokens(fits))
        assert engine.last_compression_status != "input_too_large"
        with pytest.raises(OversizedTurnError) as caught:
            engine.compress([over], current_tokens=count_message_tokens(over))

    error = caught.value
    assert error.overage_tokens == 1
    assert error.provider_budget == context_length
    assert error.budget_basis == "margin_leaves_no_budget"
    guard = engine.get_status()["oversized_turn_guard"]
    assert guard["enabled"] is True
    assert guard["reason"] == "margin_leaves_no_budget"
    assert guard["margin_tokens"] == max(reserve, 16_000)
    assert guard["configured_budget"] == context_length - max(reserve, 16_000) <= 0
    assert guard["provider_budget"] == context_length
    warnings = [r for r in caplog.records if "leaves no budget" in r.getMessage()]
    assert len(warnings) == 1  # once per configuration, not every turn


def test_known_16k_window_refuses_a_17k_turn(make_engine):
    """Quickfire's exact case: 17,004 tokens in a known 16,000 window, default reserve."""
    engine = make_engine(context_length=16_000)
    messages = [_turn_of(17_004)]
    snapshot = copy.deepcopy(messages)

    assert engine.should_compress_preflight(messages) is True
    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=count_messages_tokens(messages))

    assert caught.value.overage_tokens == 1_004
    assert messages == snapshot
    assert engine.get_status()["overflow_recovery_failed"] is True


def test_reserve_above_window_still_refuses_beyond_the_window(make_engine):
    """70,000 reserve on a 64,000 window: small turns pass, a turn above the window raises."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=70_000)
    small = [_turn_of(1_004)]
    engine.compress(small, current_tokens=count_messages_tokens(small))
    assert engine.last_compression_status != "input_too_large"
    with pytest.raises(OversizedTurnError):
        engine.compress([_turn_of(64_001)], current_tokens=64_001)


def test_unknown_window_control_never_refuses(make_engine):
    """The only disabled state: no known window, so no budget to compare against."""
    engine = make_engine(context_length=0)
    messages = [_turn_of(70_000)]

    engine.compress(messages, current_tokens=count_messages_tokens(messages))

    assert engine.last_compression_status != "input_too_large"
    guard = engine.get_status()["oversized_turn_guard"]
    assert guard["enabled"] is False and guard["reason"] == "context_length_unknown"


def test_guard_state_reports_unknown_window():
    state = oversized_turn_guard_state(context_length=0, reserve_tokens_floor=0)
    assert state["enabled"] is False and state["reason"] == "context_length_unknown"


def test_max_assembly_tokens_applies_via_min(make_engine):
    """Design line 63: ``max_assembly_tokens`` still applies via min."""
    engine = make_engine(context_length=200_000, max_assembly_tokens=1_000)
    messages = [SYSTEM, _user("word " * 5_000)]
    snapshot = copy.deepcopy(messages)

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=count_messages_tokens(messages))

    assert caught.value.provider_budget == 1_000
    assert caught.value.max_assembly_tokens == 1_000
    assert messages == snapshot
    assert oversized_turn_provider_budget(
        context_length=200_000, reserve_tokens_floor=0, max_assembly_tokens=1_000
    ) == 1_000
    # A cap larger than the window budget changes nothing.
    assert oversized_turn_provider_budget(
        context_length=200_000, reserve_tokens_floor=0, max_assembly_tokens=900_000
    ) == 184_000


def test_max_assembly_tokens_boundary(make_engine):
    newest = _user("word " * 3_000)
    overhead = count_message_tokens(SYSTEM)
    cap = count_message_tokens(newest) + overhead
    messages = [SYSTEM, newest]
    fits = make_engine(context_length=200_000, max_assembly_tokens=cap)
    fits.compress(list(messages), current_tokens=count_messages_tokens(messages))
    assert fits.last_compression_status != "input_too_large"

    over = make_engine(context_length=200_000, max_assembly_tokens=cap - 1)
    with pytest.raises(OversizedTurnError) as caught:
        over.compress(list(messages), current_tokens=count_messages_tokens(messages))
    assert caught.value.overage_tokens == 1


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


# --- Quickfire round 1 -------------------------------------------------------


def test_large_host_overhead_is_charged_in_full(make_engine):
    """Quickfire P2-1: 64K window, 16K reserve, 35,004 newest, 30,000 host-only gap.

    The old guard capped the gap at a quarter of the budget (12,000) and let a
    request bigger than the whole window through as ``noop``. Proven host
    overhead is still charged in full.
    """
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    _prove_host_overhead(engine, 30_000)
    newest = _turn_of(35_004)
    messages = [newest]  # no listed anchors: all overhead comes from the host
    newest_tokens = count_message_tokens(newest)
    host_gap = 30_000
    current_tokens = count_messages_tokens(messages) + host_gap
    assert current_tokens > 64_000

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=current_tokens)

    error = caught.value
    assert error.overhead_tokens == host_gap
    assert error.host_gap_tokens == host_gap
    assert error.overhead_known is True
    assert error.overhead_source.startswith("listed+host_gap(")
    assert error.provider_budget == 48_000
    assert error.overage_tokens == newest_tokens + host_gap - 48_000
    assert engine.get_status()["oversized_turn"]["host_gap_tokens"] == host_gap


def test_large_host_overhead_boundary(make_engine):
    """With 30,000 of host overhead, budget-overhead fits and one more token does not."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    host_gap = 30_000
    _prove_host_overhead(engine, host_gap)
    fits = _turn_of(48_000 - host_gap)
    engine.compress([fits], current_tokens=count_message_tokens(fits) + host_gap)
    assert engine.last_compression_status != "input_too_large"

    over = _turn_of(48_000 - host_gap + 1)
    with pytest.raises(OversizedTurnError) as caught:
        engine.compress([over], current_tokens=count_message_tokens(over) + host_gap)
    assert caught.value.overage_tokens == 1


# --- Quickfire round 2 -------------------------------------------------------
#
# The host's figure is measured against its own messages with its own
# estimator (Hermes' ``estimate_messages_tokens_rough``), so a plain estimate
# leaves exactly the system prompt and tool schemas the plugin cannot see.
# Once proven (round 3), that overhead is charged in full: never rejected for
# its size, never discounted for history.


@pytest.mark.parametrize("gap", [47_999, 48_000, 60_000])
def test_real_host_overhead_at_and_past_the_budget_is_still_charged(make_engine, gap):
    """P2-1, first shape: 64K/16K reserve, 20,004 newest, host-only gap at the cutoff.

    Round 2 dropped the gap once it reached the budget (47,999 raised, 48,000
    returned noop). The refusal is now continuous across the cutoff.
    """
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    _prove_host_overhead(engine, gap)
    newest = _turn_of(20_004)

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress([newest], current_tokens=20_004 + gap)

    error = caught.value
    assert error.overhead_tokens == gap
    assert error.host_gap_tokens == gap
    assert error.overhead_known is True
    assert error.overage_tokens == 20_004 + gap - 48_000
    assert error.to_dict()["overhead_alone_exceeds_budget"] is (gap >= 48_000)


def test_real_host_overhead_with_history_is_not_discounted(make_engine, cheap_summaries):
    """P2-1, second shape: 40,001 history + 35,004 newest + a real 20,000 gap.

    Round 2 took a quarter of the history (10,001) off the gap and compacted.
    """
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000, leaf_chunk_tokens=5_000)
    _prove_host_overhead(engine, 20_000)
    reply = {"role": "assistant", "content": "ok"}
    history = [_turn_of(40_001 - count_message_tokens(reply)), reply]
    newest = _turn_of(35_004)
    messages = [*history, newest]
    assert count_messages_tokens(history) == 40_001

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=count_messages_tokens(messages) + 20_000)

    assert caught.value.overhead_tokens == 20_000
    assert caught.value.overage_tokens == 7_004


def test_control_real_overhead_with_history_that_fits(make_engine, cheap_summaries):
    """Control: the same history and gap with a turn that fits compacts normally."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000, leaf_chunk_tokens=5_000)
    _prove_host_overhead(engine, 20_000)
    history = [_turn_of(39_995), {"role": "assistant", "content": "ok"}]
    newest = _turn_of(28_000)
    messages = [*history, newest]

    result = engine.compress(messages, current_tokens=count_messages_tokens(messages) + 20_000)

    assert engine.last_compression_status != "input_too_large"
    assert newest in result


def test_control_real_overhead_exactly_at_the_cutoff_fits(make_engine):
    """Control: newest + real overhead == budget is sent."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    _prove_host_overhead(engine, 48_000 - 20_004)
    newest = _turn_of(20_004)
    engine.compress([newest], current_tokens=20_004 + (48_000 - 20_004))
    assert engine.last_compression_status != "input_too_large"


@pytest.fixture
def host_estimator(monkeypatch):
    """Install a stand-in for Hermes' ``agent.model_metadata`` estimator.

    It counts every message as ceil(chars / 3) + 1, deliberately different
    from the plugin's counter (cl100k or chars / 4), as the real host
    estimator differs from cl100k.
    """
    import sys
    import types

    from hermes_lcm import oversized_turn

    def estimate(messages):
        return sum(-(-len(str(m.get("content") or "")) // 3) + 1 for m in messages)

    module = types.ModuleType("agent.model_metadata")
    module.estimate_messages_tokens_rough = estimate
    monkeypatch.setitem(sys.modules, "agent.model_metadata", module)
    monkeypatch.setattr(oversized_turn, "_host_estimator_import_attempted", False)
    return estimate


def test_host_gap_is_measured_with_the_host_estimator(make_engine, cheap_summaries, host_estimator):
    """History the two estimators count differently is not mistaken for overhead.

    The stand-in host estimator counts the history differently from the
    plugin. Only the real 20,000 gap is charged; the drift is not.
    """
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000, leaf_chunk_tokens=5_000)
    history = [_user("red " * 40_000), {"role": "assistant", "content": "ok"}]
    newest = _turn_of(35_004)
    messages = [*history, newest]
    real_overhead = 20_000
    # Proof from two earlier plain estimates, measured with the host estimator.
    for text in ("a", "bb" * 50):
        engine._oversized_newest_turn([_user(text)], host_estimator([_user(text)]) + real_overhead)
        engine.update_from_response({"prompt_tokens": 100, "completion_tokens": 1})
    host_figure = host_estimator(messages) + real_overhead
    assert host_figure - count_messages_tokens(messages) != real_overhead  # estimators disagree

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=host_figure)

    error = caught.value
    assert error.overhead_source == "listed+host_gap(host_estimator)"
    assert error.host_gap_tokens == real_overhead
    assert error.overage_tokens == 35_004 + real_overhead - 48_000


def test_host_estimator_control_fitting_turn_with_drift_compacts(make_engine, cheap_summaries, host_estimator):
    """Control: the host overcounts history a lot, but no fixed overhead exists."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000, leaf_chunk_tokens=5_000)
    history = [_user("red " * 90_000), {"role": "assistant", "content": "ok"}]
    newest = _turn_of(30_000)
    messages = [*history, newest]
    host_figure = host_estimator(messages)
    # Pure estimator drift: charged as overhead it would refuse a fitting turn.
    assert 30_000 + host_figure - count_messages_tokens(messages) > 48_000

    engine.compress(messages, current_tokens=host_figure)  # must not raise

    assert engine.last_compression_status != "input_too_large"
    assert engine.get_status()["oversized_turn"] is None


def test_genuine_refusal_does_not_compact_or_summarize(make_engine, monkeypatch):
    """A refusal raises before any summary or assembly: nothing is compacted."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000, leaf_chunk_tokens=5_000)
    summaries = []
    monkeypatch.setattr(
        escalation, "_invoke_summary_llm_chain", lambda *a, **kw: summaries.append(1) or "S."
    )
    history = [_turn_of(39_995), {"role": "assistant", "content": "ok"}]
    messages = [*history, _turn_of(35_004)]
    _prove_host_overhead(engine, 20_000)

    with pytest.raises(OversizedTurnError):
        engine.compress(messages, current_tokens=count_messages_tokens(messages) + 20_000)

    assert summaries == []
    assert engine._dag.get_session_nodes("oversized") == []
    assert engine._store.get_session_count("oversized") == len(messages)


def _start_boundary_cooldown(engine):
    engine._last_boundary_skip_time = __import__("time").time()
    assert engine._compression_boundary_cooldown_active()


def test_cooldown_does_not_hide_the_refusal_from_either_hook(make_engine, monkeypatch):
    """Quickfire P2-2: a 65,004-token turn in a 64K window during a boundary cooldown."""
    engine = make_engine(context_length=64_000)
    messages = [_turn_of(65_004)]
    summaries = []
    monkeypatch.setattr(
        escalation, "_invoke_summary_llm_chain", lambda *a, **kw: summaries.append(1) or "S."
    )
    _start_boundary_cooldown(engine)

    # Turn-start host path: preflight ingests, then asks for compress().
    assert engine.should_compress_preflight(messages) is True
    # In-loop host path: should_compress() is consulted with the host figure.
    assert engine.should_compress(count_messages_tokens(messages)) is True
    with pytest.raises(OversizedTurnError):
        engine.compress(messages, current_tokens=count_messages_tokens(messages))
    assert engine._compression_boundary_cooldown_active()
    assert summaries == []


@pytest.mark.parametrize("order", ["hermes", "preflight_first"])
def test_cooldown_host_overhead_only_refusal_reaches_compress(make_engine, monkeypatch, order):
    """Round 2, P2-2: sole 35,004 turn, host total 55,004 (20,000 fixed), 64K/16K, cooldown.

    ``hermes`` is the turn-start order: should_compress(figure) runs before
    any ingest. ``preflight_first`` is the review's order: preflight ingests,
    then the in-loop should_compress(55004) pairs the figure with that
    pending request.
    """
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    messages = [_turn_of(35_004)]
    host_total = 55_004
    summaries = []
    monkeypatch.setattr(
        escalation, "_invoke_summary_llm_chain", lambda *a, **kw: summaries.append(1) or "S."
    )
    _prove_host_overhead(engine, 20_000)
    _start_boundary_cooldown(engine)

    if order == "hermes":
        # Nothing ingested for this turn yet; the figure alone is over the
        # budget, so the turn-start check asks for one admission pass.
        assert engine.should_compress(host_total) is True
    else:
        assert engine.should_compress_preflight(messages) is False  # no host figure yet
        assert engine.should_compress(host_total) is True
    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=host_total)

    assert caught.value.overage_tokens == 7_004
    assert caught.value.host_gap_tokens == 20_000
    assert engine._compression_boundary_cooldown_active()
    assert summaries == []


def test_preflight_charges_the_figure_from_the_preceding_should_compress(make_engine):
    """No cooldown, 64K window, no reserve: the threshold (54,400) sits above the
    guard's budget (64,000 - 16,000 margin = 48,000).

    Hermes calls should_compress(figure); below the threshold it says no and
    Hermes calls should_compress_preflight(messages) on the list it measured.
    That probe charges the figure's host gap, so a 35,004 turn with ~19,400 of
    tool schemas is refused rather than sent.
    """
    engine = make_engine(context_length=64_000)
    messages = [_turn_of(35_004)]
    figure = engine.threshold_tokens - 1
    assert 48_000 < figure < engine.threshold_tokens
    _prove_host_overhead(engine, figure - 35_004)

    assert engine.should_compress(figure) is False
    assert engine.should_compress_preflight(messages) is True
    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=figure)
    assert caught.value.host_gap_tokens == figure - 35_004


def test_preflight_figure_is_spent_after_one_hook_call_or_a_response(make_engine):
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    figure = engine.threshold_tokens - 1
    assert engine.should_compress(figure) is False
    engine.should_compress_preflight([_user("hello")])  # consumes it
    assert engine._host_tokens_for_preflight is None
    assert engine.should_compress(figure) is False
    engine.update_from_response({"prompt_tokens": 1_000, "completion_tokens": 10})
    assert engine._host_tokens_for_preflight is None
    assert engine._active_replay_view_pending_send is False


def test_cooldown_fitting_turn_with_host_overhead_is_not_requested(make_engine, monkeypatch):
    """Control: 20,000 host overhead with a turn that fits, after ingest: no request, no summary."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000, leaf_chunk_tokens=5_000)
    backlog = [_user(f"Turn {i}." + " red" * 6_000) for i in range(6)]
    messages = [SYSTEM, *backlog, _turn_of(20_000)]
    host_total = count_messages_tokens(messages) + 20_000
    summaries = []
    monkeypatch.setattr(
        escalation, "_invoke_summary_llm_chain", lambda *a, **kw: summaries.append(1) or "S."
    )
    _start_boundary_cooldown(engine)

    assert engine.should_compress_preflight(messages) is False
    # The pending view is checked with the figure: 20,000 + 20,000 fits 48,000.
    assert engine.should_compress(host_total) is False
    assert summaries == []


def test_cooldown_in_loop_hook_alone_requests_one_admission_pass(make_engine, monkeypatch):
    """Hermes' cheap turn-start gate can skip both hooks for a short transcript.

    Then only the in-loop should_compress(55,004) runs, before any ingest. A
    figure above the budget earns one no-summary admission pass; compress()
    ingests and refuses. Found with the real host (probe_host_r3).
    """
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    messages = [_turn_of(35_004)]
    summaries = []
    monkeypatch.setattr(
        escalation, "_invoke_summary_llm_chain", lambda *a, **kw: summaries.append(1) or "S."
    )
    _prove_host_overhead(engine, 20_000)
    _start_boundary_cooldown(engine)

    assert engine.should_compress(55_004) is True
    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=55_004)
    assert caught.value.overage_tokens == 7_004
    assert summaries == []


def test_cooldown_admission_pass_over_fitting_backlog_runs_no_summary_and_is_one_shot(
    make_engine, monkeypatch
):
    """Control: a figure over budget from backlog, not the turn: one pass, no summary."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000, leaf_chunk_tokens=5_000)
    backlog = [_user(f"Turn {i}." + " red" * 6_000) for i in range(10)]
    messages = [SYSTEM, *backlog, _user("hello")]
    host_total = count_messages_tokens(messages)
    assert host_total > 48_000
    summaries = []
    monkeypatch.setattr(
        escalation, "_invoke_summary_llm_chain", lambda *a, **kw: summaries.append(1) or "S."
    )
    _start_boundary_cooldown(engine)

    assert engine.should_compress(host_total) is True
    engine.compress(messages, current_tokens=host_total)
    assert engine.last_compression_status != "input_too_large"
    assert summaries == []
    assert engine._dag.get_session_nodes("oversized") == []
    # One pass per request: the host re-checks and sends.
    assert engine.should_compress(host_total) is False
    engine.update_from_response({"prompt_tokens": host_total, "completion_tokens": 5})
    assert engine._oversized_turn_admission_spent is False


def test_cooldown_should_compress_alone_reads_only_a_fresh_view(make_engine):
    engine = make_engine(context_length=64_000)
    big = [_user("word " * 65_000)]
    _start_boundary_cooldown(engine)
    # Nothing ingested yet and a figure within the budget: no request.
    assert engine.should_compress(40_000) is False
    engine._ingest_messages(big)
    # The ingested view is checked with the figure: the turn alone is over.
    assert engine.should_compress(40_000) is True
    with pytest.raises(OversizedTurnError):
        engine.compress(big, current_tokens=40_000)
    # The view was consumed. The refusal ended that request, so a later
    # request whose figure alone is over the budget gets its own pass.
    assert engine.should_compress(40_000) is False
    assert engine.should_compress(70_000) is True


def test_cooldown_still_holds_back_fitting_backlog(make_engine, monkeypatch):
    """The control: a fitting turn over backlog launches no summary during the cooldown."""
    engine = make_engine(context_length=64_000, leaf_chunk_tokens=5_000)
    backlog = [_user(f"Turn {i}." + " red" * 6_000) for i in range(10)]
    messages = [SYSTEM, *backlog, _user("hello")]
    assert count_messages_tokens(messages) > 0.85 * 64_000
    summaries = []
    monkeypatch.setattr(
        escalation, "_invoke_summary_llm_chain", lambda *a, **kw: summaries.append(1) or "S."
    )
    _start_boundary_cooldown(engine)

    assert engine.should_compress_preflight(messages) is False
    assert engine.should_compress(count_messages_tokens(messages)) is False
    assert engine._oversized_turn_only_request is False
    assert summaries == []


def test_oversized_request_that_turns_out_to_fit_runs_no_summary(make_engine, monkeypatch):
    """If compress() finds the turn fits after all, the cooldown still blocks summaries."""
    engine = make_engine(context_length=64_000, leaf_chunk_tokens=5_000)
    backlog = [_user(f"Turn {i}." + " red" * 6_000) for i in range(10)]
    big = _user("word " * 65_000)
    summaries = []
    monkeypatch.setattr(
        escalation, "_invoke_summary_llm_chain", lambda *a, **kw: summaries.append(1) or "S."
    )
    _start_boundary_cooldown(engine)
    assert engine.should_compress_preflight([SYSTEM, *backlog, big]) is True

    # The host calls compress() with a transcript where a reply now follows.
    later = [SYSTEM, *backlog, big, {"role": "assistant", "content": "ok"}, _user("hi")]
    engine.compress(later, current_tokens=count_messages_tokens(later))

    assert engine.last_compression_status != "input_too_large"
    assert summaries == []


def test_empty_compress_clears_guard_state(make_engine):
    """Quickfire P3: guard fields describe one compress() call, empty included."""
    engine = make_engine(context_length=64_000)
    with pytest.raises(OversizedTurnError):
        engine.compress([SYSTEM, _user("word " * 80_000)])
    status = engine.get_status()
    assert status["oversized_turn"] is not None
    assert status["overflow_recovery_failed"] is True

    assert engine.compress([]) == []

    status = engine.get_status()
    assert engine.last_compression_status == "noop"
    assert status["oversized_turn"] is None
    assert status["overflow_recovery_failed"] is False


def test_empty_compress_keeps_an_assembly_owned_recovery_flag(make_engine):
    engine = make_engine(context_length=64_000)
    engine._last_overflow_recovery_failed = True  # set by an assembly attempt, not the guard
    engine.compress([])
    assert engine.get_status()["overflow_recovery_failed"] is True


def test_error_is_importable_from_the_documented_path():
    from hermes_lcm.errors import OversizedTurnError as Public, OVERSIZED_TURN_ERROR_CODE as code

    assert Public is OversizedTurnError
    assert code == "lcm_input_too_large"



# --- Quickfire round 3 -------------------------------------------------------
#
# P2-1 (approved option A): Hermes' figure is often provider usage plus an
# estimate of what was appended since. The gap left after subtracting an
# estimate of the messages is then not fixed overhead, so it is charged only
# once proven (``_prove_host_overhead``).


def _anchored_figure(messages, real_prior, priced):
    """Hermes' anchored pressure: real usage for ``priced`` rows + estimate of the rest."""
    return real_prior + count_messages_tokens(messages[priced:])


def test_anchored_figure_drift_is_not_fixed_overhead(make_engine, cheap_summaries):
    """Round 3 P2-1: 64K/48K budget, 32,005 new turn, anchored on compactable history.

    The provider reported 53,000 prompt tokens for ~33,000 estimated tokens of
    history, so the figure is ~20K above the estimate of the list. Round 2
    charged that difference as overhead and refused 3,982 over without
    compacting. Unproven, it is now reported, not charged, and the backlog
    compacts.
    """
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000,
                         fresh_tail_count=1, leaf_chunk_tokens=5_000)
    history = [_user(" red" * 33_000), {"role": "assistant", "content": "ok"}]
    newest = _turn_of(32_005)
    messages = [*history, newest]
    figure = _anchored_figure(messages, 53_000 + 1, priced=2)
    drift = figure - count_messages_tokens(messages)
    assert 32_005 + drift > 48_000  # charged, the drift alone would refuse

    engine.compress(messages, current_tokens=figure)

    # Not refused: the backlog is compacted, as without the guard. What the
    # pre-existing overflow recovery then assembles is outside this guard.
    assert engine.last_compression_status == "compacted"
    assert engine.get_status()["oversized_turn"] is None
    assert len(engine._dag.get_session_nodes("oversized")) >= 1


def test_anchored_figure_drift_does_not_raise_proven_overhead(make_engine, cheap_summaries):
    """Drift upward on top of proven overhead: only the proven amount is charged."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000,
                         fresh_tail_count=1, leaf_chunk_tokens=5_000)
    _prove_host_overhead(engine, 4_000)
    history = [_user(" red" * 33_000), {"role": "assistant", "content": "ok"}]
    newest = _turn_of(32_005)
    messages = [*history, newest]
    figure = _anchored_figure(messages, 53_000 + 1, priced=2) + 4_000

    engine.compress(messages, current_tokens=figure)

    assert engine.last_compression_status == "compacted"  # 32,005 + 4,000 fits
    assert engine.get_status()["oversized_turn"] is None


def test_anchored_figure_drift_downward_does_not_hide_proven_overhead(make_engine):
    """Drift the other way: history the provider counts as fewer tokens than the
    estimate shrinks the observed gap, but the proven overhead is still charged."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    _prove_host_overhead(engine, 20_000)
    history = [_user(" red" * 33_000), {"role": "assistant", "content": "ok"}]
    newest = _turn_of(35_004)
    messages = [*history, newest]
    # Real usage 18,000 below the estimate of the history: observed gap ~2,000.
    real_prior = count_messages_tokens(history) - 18_000 + 20_000
    figure = _anchored_figure(messages, real_prior, priced=2)
    assert figure - count_messages_tokens(messages) < 20_000

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=figure)

    error = caught.value
    assert error.host_gap_tokens == 20_000
    assert error.overhead_known is True
    assert error.observed_host_gap_tokens == figure - count_messages_tokens(messages)
    assert error.overage_tokens == 35_004 + 20_000 - 48_000


def test_unproven_gap_is_reported_and_only_the_turn_is_checked(make_engine):
    """No proof yet: a turn that alone exceeds the budget is still refused, with
    the host gap reported but not charged."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    newest = _turn_of(48_001)

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress([newest], current_tokens=48_001 + 9_000)

    error = caught.value
    assert error.overhead_tokens == 0
    assert error.overhead_known is False
    assert error.overhead_source == "listed;host_gap_unverified"
    assert error.observed_host_gap_tokens == 9_000
    assert error.overage_tokens == 1


def test_unproven_gap_control_turn_at_budget_is_sent(make_engine):
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    engine.compress([_turn_of(48_000)], current_tokens=48_000 + 9_000)
    assert engine.last_compression_status != "input_too_large"


def test_constant_gap_within_one_usage_epoch_is_not_proof(make_engine):
    """One anchor prices a growing list with a constant gap; that is not proof."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    for text in ("one", "two two", "three three three"):
        probe = [_user(text)]
        engine._oversized_newest_turn(probe, count_messages_tokens(probe) + 20_000)
    assert engine._host_overhead_evidence.proven_tokens() is None
    engine.update_from_response({"prompt_tokens": 100, "completion_tokens": 1})
    probe = [_user("four four four four")]
    engine._oversized_newest_turn(probe, count_messages_tokens(probe) + 20_000)
    assert engine._host_overhead_evidence.proven_tokens() == 20_000


def test_same_list_in_two_epochs_is_not_proof(make_engine):
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    probe = [_user("same list")]
    for _ in range(2):
        engine._oversized_newest_turn(probe, count_messages_tokens(probe) + 20_000)
        engine.update_from_response({"prompt_tokens": 100, "completion_tokens": 1})
    assert engine._host_overhead_evidence.proven_tokens() is None


def test_proof_resets_with_the_session_and_the_model(make_engine):
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    _prove_host_overhead(engine, 20_000)
    engine.update_model("other-model", 64_000)
    assert engine._host_overhead_evidence.proven_tokens() is None
    _prove_host_overhead(engine, 20_000)
    engine._reset_session_counters()
    assert engine._host_overhead_evidence.proven_tokens() is None


# P2-2: cooldown admission state is scoped to one request.

_COOLDOWN_TOOLS = 20_024


def _cooldown_engine(make_engine, monkeypatch, summaries):
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    monkeypatch.setattr(
        escalation, "_invoke_summary_llm_chain", lambda *a, **kw: summaries.append(1) or "S."
    )
    _prove_host_overhead(engine, _COOLDOWN_TOOLS)
    _start_boundary_cooldown(engine)
    return engine


def test_cooldown_completed_turn_ingest_does_not_suppress_the_next_request(
    make_engine, monkeypatch
):
    """Round 3 P2-2 (1): post_llm_call ingests the finished [user, assistant]
    transcript after the response. That view must not stand in for the next
    request: the figure-only check still asks for the admission pass."""
    summaries = []
    engine = _cooldown_engine(make_engine, monkeypatch, summaries)
    history = [_user("small prior request"), {"role": "assistant", "content": "ok"}]
    engine.update_from_response({"prompt_tokens": 30, "completion_tokens": 1})
    engine.ingest(history)  # what the registered post_llm_call hook does
    assert engine._active_replay_view_pending_send is False

    messages = [*history, _turn_of(32_005)]
    figure = count_messages_tokens(messages) + _COOLDOWN_TOOLS
    assert engine.should_compress(figure) is True
    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=figure)
    assert caught.value.host_gap_tokens == _COOLDOWN_TOOLS
    assert summaries == []


def test_cooldown_refusal_does_not_spend_the_next_attempts_admission_pass(
    make_engine, monkeypatch
):
    """Round 3 P2-2 (2): the same refused request sent again in one cooldown is
    checked again; the first refusal does not leave the pass spent."""
    summaries = []
    engine = _cooldown_engine(make_engine, monkeypatch, summaries)
    history = [_user("small prior request"), {"role": "assistant", "content": "ok"}]
    messages = [*history, _turn_of(32_005)]
    figure = count_messages_tokens(messages) + _COOLDOWN_TOOLS

    for _attempt in (1, 2):
        engine.begin_turn_request()  # pre_llm_call of each attempt
        assert engine.should_compress(figure) is True
        with pytest.raises(OversizedTurnError):
            engine.compress(list(messages), current_tokens=figure)
        assert engine.last_compression_status == "input_too_large"
    # Even without a pre_llm_call in between (an in-turn retry), the refusal
    # ended the request, so the check runs again.
    assert engine.should_compress(figure) is True
    assert summaries == []
    assert engine._compression_boundary_cooldown_active()


def test_refusal_status_clears_when_a_later_request_is_sent(make_engine, monkeypatch):
    summaries = []
    engine = _cooldown_engine(make_engine, monkeypatch, summaries)
    figure = 32_005 + _COOLDOWN_TOOLS
    assert engine.should_compress(figure) is True
    with pytest.raises(OversizedTurnError):
        engine.compress([_turn_of(32_005)], current_tokens=figure)
    assert engine.get_status()["oversized_turn"] is not None

    engine.begin_turn_request()
    assert engine.should_compress(500 + _COOLDOWN_TOOLS) is False  # small turn fits
    engine.update_from_response({"prompt_tokens": 600, "completion_tokens": 3})
    status = engine.get_status()
    assert status["oversized_turn"] is None
    assert status["overflow_recovery_failed"] is False
    assert engine.last_compression_status != "input_too_large"


def test_usage_less_response_also_ends_the_request(make_engine, monkeypatch):
    summaries = []
    engine = _cooldown_engine(make_engine, monkeypatch, summaries)
    figure = 32_005 + _COOLDOWN_TOOLS
    assert engine.should_compress(figure) is True
    with pytest.raises(OversizedTurnError):
        engine.compress([_turn_of(32_005)], current_tokens=figure)
    engine.note_usage_less_response()
    assert engine.get_status()["oversized_turn"] is None
    assert engine.last_compression_status != "input_too_large"


def test_cooldown_admission_pass_for_fitting_input_runs_no_summary(make_engine, monkeypatch):
    """Control: an admission pass after a completed-turn ingest, whose turn fits
    after all, runs zero summaries and leaves the DAG empty."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000, leaf_chunk_tokens=5_000)
    summaries = []
    monkeypatch.setattr(
        escalation, "_invoke_summary_llm_chain", lambda *a, **kw: summaries.append(1) or "S."
    )
    backlog = [_user(f"Turn {i}." + " red" * 6_000) for i in range(10)]
    completed = [SYSTEM, *backlog, {"role": "assistant", "content": "ok"}]
    messages = [*completed, _user("hello")]
    figure = count_messages_tokens(messages)
    assert figure > 48_000
    engine.update_from_response({"prompt_tokens": 30, "completion_tokens": 1})
    engine.ingest(completed)
    _start_boundary_cooldown(engine)

    assert engine.should_compress(figure) is True
    engine.compress(messages, current_tokens=figure)
    assert engine.last_compression_status != "input_too_large"
    assert summaries == []
    assert engine._dag.get_session_nodes("oversized") == []


# P2-3: the physical-window fallback prices the same request.


@pytest.mark.parametrize("delta,raises", [(0, False), (1, True)])
def test_physical_window_fallback_charges_proven_overhead(make_engine, caplog, delta, raises):
    """16,000 window, 2,000 proven fixed overhead: 14,000 fits, 14,001 is refused.

    Round 2 dropped the host gap on this path, so a 15,005 turn with 2,000 of
    overhead (17,005 in a 16,000 window) came back ``noop``.
    """
    engine = make_engine(context_length=16_000)
    with caplog.at_level("WARNING"):
        _prove_host_overhead(engine, 2_000)
        newest = _turn_of(14_000 + delta)
        if raises:
            with pytest.raises(OversizedTurnError) as caught:
                engine.compress([newest], current_tokens=14_000 + delta + 2_000)
            error = caught.value
            assert error.overage_tokens == 1
            assert error.host_gap_tokens == 2_000
            assert error.budget_basis == "margin_leaves_no_budget"
            assert error.provider_budget == 16_000
        else:
            engine.compress([newest], current_tokens=14_000 + 2_000)
            assert engine.last_compression_status != "input_too_large"
    guard = engine.get_status()["oversized_turn_guard"]
    assert guard["reason"] == "margin_leaves_no_budget"
    assert guard["configured_budget"] == 0
    assert "configuration is invalid" in caplog.text


def test_physical_window_fallback_review_case_15005_plus_2000(make_engine):
    engine = make_engine(context_length=16_000)
    _prove_host_overhead(engine, 2_000)
    with pytest.raises(OversizedTurnError) as caught:
        engine.compress([_turn_of(15_005)], current_tokens=15_005 + 2_000)
    assert caught.value.overage_tokens == 1_005
