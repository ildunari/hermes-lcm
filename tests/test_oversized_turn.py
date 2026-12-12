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


def _turn_of(tokens, role="user"):
    """A message that counts as exactly ``tokens`` with the active counter."""

    def msg(text):
        return {"role": role, "content": text}

    lo, hi = 0, tokens * 8
    while lo < hi:  # shortest "w w w ..." text that reaches the target
        mid = (lo + hi) // 2
        if count_message_tokens(msg("w " * mid)) >= tokens:
            hi = mid
        else:
            lo = mid + 1
    text = "w " * lo
    while count_message_tokens(msg(text)) > tokens:
        text = text[:-1]
    while count_message_tokens(msg(text)) < tokens:
        text += "w"
    assert count_message_tokens(msg(text)) == tokens
    return msg(text)


def _system_of(tokens):
    """A leading system prompt of exactly ``tokens``: overhead the guard can attribute."""
    return _turn_of(tokens, role="system")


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


def test_unattributed_host_gap_does_not_push_a_fitting_turn_over(make_engine):
    """Option A: a gap in the host figure the plugin cannot attribute (tool
    schemas, or drift on usage-anchored history) is not charged. The turn that
    fits with the listed system message is sent; a real overflow is left to
    the provider's own error."""
    newest = _user("word " * 60_000)
    listed = count_message_tokens(SYSTEM)
    context_length = _context_for(
        newest, overhead_tokens=listed, margin=OVERSIZED_TURN_MIN_MARGIN_TOKENS, delta=0
    )
    engine = make_engine(context_length=context_length)
    messages = [SYSTEM, newest]
    host_extra = 5_000

    engine.compress(messages, current_tokens=count_messages_tokens(messages) + host_extra)
    assert engine.last_compression_status != "input_too_large"
    assert engine.get_status()["oversized_turn"] is None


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


def test_large_attributable_overhead_is_charged_in_full(make_engine):
    """Quickfire P2-1: 64K window, 16K reserve, 35,004 newest, 30,000 fixed overhead.

    The old guard capped overhead at a quarter of the budget (12,000) and let a
    request bigger than the whole window through as ``noop``. Overhead the
    guard can attribute (the leading system prompt) is charged in full.
    """
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    messages = [_system_of(30_000), _turn_of(35_004)]
    current_tokens = count_messages_tokens(messages)
    assert current_tokens > 64_000

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=current_tokens)

    error = caught.value
    assert error.overhead_tokens == error.listed_overhead_tokens == 30_000
    assert error.host_gap_tokens == 0
    assert error.overhead_source == "listed"
    assert error.provider_budget == 48_000
    assert error.overage_tokens == 35_004 + 30_000 - 48_000
    assert engine.get_status()["oversized_turn"]["overhead_tokens"] == 30_000


def test_large_attributable_overhead_boundary(make_engine):
    """With 30,000 of listed overhead, budget-overhead fits and one more token does not."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    system = _system_of(30_000)
    fits = [system, _turn_of(48_000 - 30_000)]
    engine.compress(fits, current_tokens=count_messages_tokens(fits))
    assert engine.last_compression_status != "input_too_large"

    over = [system, _turn_of(48_000 - 30_000 + 1)]
    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(over, current_tokens=count_messages_tokens(over))
    assert caught.value.overage_tokens == 1


# --- Quickfire round 2 -------------------------------------------------------
#
# Fixed overhead the guard can attribute (the leading system prompt) is
# charged in full: never rejected for its size, never discounted for history.
# What the host adds beyond its messages is measured with Hermes' own
# estimator, but only reported (round 4: it cannot be attributed).


@pytest.mark.parametrize("overhead", [47_999, 48_000, 60_000])
def test_real_overhead_at_and_past_the_budget_is_still_charged(make_engine, overhead):
    """P2-1, first shape: 64K/16K reserve, 20,004 newest, fixed overhead at the cutoff.

    Round 2 dropped the overhead once it reached the budget (47,999 raised,
    48,000 returned noop). The refusal is continuous across the cutoff.
    """
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    messages = [_system_of(overhead), _turn_of(20_004)]

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=count_messages_tokens(messages))

    error = caught.value
    assert error.overhead_tokens == overhead
    assert error.host_gap_tokens == 0
    assert error.overage_tokens == 20_004 + overhead - 48_000
    assert error.to_dict()["overhead_alone_exceeds_budget"] is (overhead >= 48_000)


def test_real_overhead_with_history_is_not_discounted(make_engine, cheap_summaries):
    """P2-1, second shape: 20,000 system + 40,001 history + 35,004 newest.

    Round 2 took a quarter of the history (10,001) off the overhead and compacted.
    """
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000, leaf_chunk_tokens=5_000)
    reply = {"role": "assistant", "content": "ok"}
    history = [_turn_of(40_001 - count_message_tokens(reply)), reply]
    newest = _turn_of(35_004)
    messages = [_system_of(20_000), *history, newest]
    assert count_messages_tokens(history) == 40_001

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=count_messages_tokens(messages))

    assert caught.value.overhead_tokens == 20_000
    assert caught.value.overage_tokens == 7_004


def test_control_real_overhead_with_history_that_fits(make_engine, cheap_summaries):
    """Control: the same history and overhead with a turn that fits compacts normally."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000, leaf_chunk_tokens=5_000)
    history = [_turn_of(39_995), {"role": "assistant", "content": "ok"}]
    newest = _turn_of(20_000)
    messages = [_system_of(20_000), *history, newest]

    result = engine.compress(messages, current_tokens=count_messages_tokens(messages))

    assert engine.last_compression_status != "input_too_large"
    assert newest in result


def test_control_real_overhead_exactly_at_the_cutoff_fits(make_engine):
    """Control: newest + fixed overhead == budget is sent."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    messages = [_system_of(48_000 - 20_004), _turn_of(20_004)]
    engine.compress(messages, current_tokens=count_messages_tokens(messages))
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


def test_host_gap_is_measured_with_the_host_estimator_and_only_reported(
    make_engine, cheap_summaries, host_estimator
):
    """The diagnostic gap carries no plugin-vs-host estimator drift on history.

    The stand-in host estimator counts the history differently from the
    plugin; the reported gap is exactly what the host added. It is not
    charged: a turn too big on its own is refused for its own size.
    """
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000, leaf_chunk_tokens=5_000)
    history = [_user("red " * 40_000), {"role": "assistant", "content": "ok"}]
    newest = _turn_of(48_001)
    messages = [*history, newest]
    host_extra = 20_000
    host_figure = host_estimator(messages) + host_extra
    assert host_figure - count_messages_tokens(messages) != host_extra  # estimators disagree

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=host_figure)

    error = caught.value
    assert error.overhead_source == "listed;host_gap_unverified"
    assert error.observed_host_gap_tokens == host_extra
    assert error.host_gap_tokens == 0
    assert error.overhead_known is False
    assert error.overage_tokens == 1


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
    messages = [_system_of(20_000), *history, _turn_of(35_004)]

    with pytest.raises(OversizedTurnError):
        engine.compress(messages, current_tokens=count_messages_tokens(messages))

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
def test_cooldown_overhead_refusal_reaches_compress(make_engine, monkeypatch, order):
    """Round 2, P2-2: 35,004 turn + 20,000 system prompt (55,004), 64K/16K, cooldown.

    ``hermes`` is the turn-start order: should_compress(figure) runs before
    any ingest. ``preflight_first`` is the review's order: preflight ingests
    and already sees the turn cannot fit; the in-loop should_compress(55004)
    pairs the figure with that pending request and agrees.
    """
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    messages = [_system_of(20_000), _turn_of(35_004)]
    host_total = count_messages_tokens(messages)
    summaries = []
    monkeypatch.setattr(
        escalation, "_invoke_summary_llm_chain", lambda *a, **kw: summaries.append(1) or "S."
    )
    _start_boundary_cooldown(engine)

    if order == "hermes":
        # Nothing ingested for this turn yet; the figure alone is over the
        # budget, so the turn-start check asks for one admission pass.
        assert engine.should_compress(host_total) is True
    else:
        assert engine.should_compress_preflight(messages) is True
        assert engine.should_compress(host_total) is True
    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=host_total)

    assert caught.value.overage_tokens == 7_004
    assert caught.value.overhead_tokens == 20_000
    assert engine._compression_boundary_cooldown_active()
    assert summaries == []


def test_preflight_does_not_charge_the_gap_in_the_preceding_figure(make_engine):
    """No cooldown, 64K window, no reserve: the threshold (54,400) sits above the
    guard's budget (64,000 - 16,000 margin = 48,000).

    Hermes calls should_compress(figure); below the threshold it says no and
    Hermes calls should_compress_preflight(messages) on the list it measured.
    The ~19,400 the figure adds may be tool schemas or usage drift; the plugin
    cannot tell, so a 35,004 turn is not refused for it (option A). The
    provider's own overflow error remains the backstop.
    """
    engine = make_engine(context_length=64_000)
    messages = [_turn_of(35_004)]
    figure = engine.threshold_tokens - 1
    assert 48_000 < figure < engine.threshold_tokens

    assert engine.should_compress(figure) is False
    assert engine.should_compress_preflight(messages) is False
    assert engine.get_status()["oversized_turn"] is None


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
    messages = [_system_of(20_000), _turn_of(35_004)]
    figure = count_messages_tokens(messages)
    summaries = []
    monkeypatch.setattr(
        escalation, "_invoke_summary_llm_chain", lambda *a, **kw: summaries.append(1) or "S."
    )
    _start_boundary_cooldown(engine)

    assert engine.should_compress(figure) is True
    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=figure)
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
# estimate of the messages is then not fixed overhead. Round 3 charged it once
# the same gap was seen twice; round 4 showed that two usage anchors over the
# same old history repeat the same drift, so the gap is never charged.


def _anchored_figure(messages, real_prior, priced):
    """Hermes' anchored pressure: real usage for ``priced`` rows + estimate of the rest."""
    return real_prior + count_messages_tokens(messages[priced:])


def test_anchored_figure_drift_is_not_fixed_overhead(make_engine, cheap_summaries):
    """Round 3 P2-1: 64K/48K budget, 32,005 new turn, anchored on compactable history.

    The provider reported 53,000 prompt tokens for ~33,000 estimated tokens of
    history, so the figure is ~20K above the estimate of the list. Round 2
    charged that difference as overhead and refused 3,982 over without
    compacting. It is reported, not charged, and the backlog compacts.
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


def test_anchored_figure_drift_downward_does_not_hide_listed_overhead(make_engine):
    """Drift the other way (the provider counts history as fewer tokens than the
    estimate, so the figure is below the estimate of the list) never lowers the
    overhead the guard can attribute: the leading system prompt is still charged."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    history = [_user(" red" * 33_000), {"role": "assistant", "content": "ok"}]
    messages = [_system_of(20_000), *history, _turn_of(35_004)]
    figure = _anchored_figure(messages, count_messages_tokens(messages[:3]) - 18_000, priced=3)
    assert figure < count_messages_tokens(messages)

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=figure)

    error = caught.value
    assert error.overhead_tokens == error.listed_overhead_tokens == 20_000
    assert error.host_gap_tokens == 0
    assert error.observed_host_gap_tokens == 0
    assert error.overage_tokens == 35_004 + 20_000 - 48_000


def test_unattributed_gap_is_reported_and_only_the_turn_is_checked(make_engine):
    """A turn that alone exceeds the budget is still refused, with the host gap
    reported but not charged."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    newest = _turn_of(48_001)

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress([newest], current_tokens=48_001 + 9_000)

    error = caught.value
    assert error.overhead_tokens == 0
    assert error.host_gap_tokens == 0
    assert error.overhead_known is False
    assert error.overhead_source == "listed;host_gap_unverified"
    assert error.observed_host_gap_tokens == 9_000
    assert error.overage_tokens == 1
    assert engine.get_status()["oversized_turn"]["observed_host_gap_tokens"] == 9_000


def test_unattributed_gap_control_turn_at_budget_is_sent(make_engine):
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    engine.compress([_turn_of(48_000)], current_tokens=48_000 + 9_000)
    assert engine.last_compression_status != "input_too_large"


def test_overhead_known_is_false_even_when_the_figure_matches_the_messages(make_engine):
    """With no gap the host may still have system prompt and tools the anchor
    absorbed, so the plugin never claims to know the full overhead."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    messages = [SYSTEM, _turn_of(48_001)]
    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=count_messages_tokens(messages))
    assert caught.value.observed_host_gap_tokens == 0
    assert caught.value.overhead_source == "listed"
    assert caught.value.overhead_known is False


def test_no_host_overhead_proof_state_remains(make_engine):
    """The round-3 proof (equal gaps across usage epochs) is gone, not just unused."""
    from hermes_lcm import oversized_turn

    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    assert not hasattr(oversized_turn, "HostOverheadEvidence")
    assert not hasattr(engine, "_host_overhead_evidence")
    assert not hasattr(engine, "_host_usage_epoch")


# --- Quickfire round 4 -------------------------------------------------------
#
# P2 (blocking): two usage anchors over the same compactable history leave the
# same gap. Round 3 took two equal gaps in two usage epochs as proof of fixed
# overhead and refused a fitting turn. Reproduced on Hermes 21c58715dd through
# AIAgent.run_conversation with cl100k mock usage: 40,046 - 20,073 and
# 72,064 - 52,091 both leave 19,973; a 32,004 newest turn was refused 3,977
# over the 48,000 budget while a cold engine compacted and sent.

_R4_DRIFT = 19_973  # real usage minus the estimate of the same old history


def _r4_session(make_engine):
    return make_engine(context_length=64_000, reserve_tokens_floor=16_000,
                       fresh_tail_count=1, leaf_chunk_tokens=5_000)


def _r4_transcript():
    old = [_user(" x" * 20_000), {"role": "assistant", "content": "done"},
           _user("one"), {"role": "assistant", "content": "done"},
           _user("two"), {"role": "assistant", "content": "done"}]
    mid = _user(" a" * 18)
    return old, mid


def _r4_final_request(engine, messages, figure):
    """Hermes' public hook order for a turn at or above the threshold."""
    assert engine.should_compress(figure) is True
    return engine.compress(messages, current_tokens=figure)


def test_two_usage_anchors_with_equal_drift_do_not_refuse_a_fitting_turn(
    make_engine, cheap_summaries
):
    """Warm engine: an anchored request, a provider usage update, then a second
    anchored request. Both figures leave the same gap; the fitting newest turn
    is compacted around and sent, not refused."""
    engine = _r4_session(make_engine)
    old, mid = _r4_transcript()

    # Request 1: Hermes priced ``old`` with real usage (drift included) and
    # adds its estimate of the new message. Below the threshold, so Hermes
    # asks should_compress(figure) and then the preflight hook.
    first = [*old, mid]
    first_figure = count_messages_tokens(old) + _R4_DRIFT + count_messages_tokens([mid])
    assert first_figure < engine.threshold_tokens
    assert engine.should_compress(first_figure) is False
    assert engine.should_compress_preflight(first) is False
    # The provider answers with real usage: Hermes installs a new anchor.
    engine.update_from_response(
        {"prompt_tokens": first_figure, "completion_tokens": 1, "total_tokens": first_figure + 1}
    )

    # Request 2: the new anchor prices the same old history, so the drift and
    # therefore the gap are unchanged.
    newest = _turn_of(32_004)
    second = [*first, {"role": "assistant", "content": "done"}, newest]
    second_figure = first_figure + count_messages_tokens(second[len(first):])
    assert second_figure - count_messages_tokens(second) == _R4_DRIFT
    assert 32_004 + _R4_DRIFT > 48_000  # charging the gap would refuse

    result = _r4_final_request(engine, second, second_figure)

    # Not refused: the backlog compacts, as on a cold engine (next test). What
    # the pre-existing assembly then keeps is outside this guard and is the
    # same on the base branch.
    assert isinstance(result, list)
    assert engine.last_compression_status == "compacted"
    assert engine.get_status()["oversized_turn"] is None
    assert len(engine._dag.get_session_nodes("oversized")) >= 1


def test_two_usage_anchors_cold_engine_control_matches(make_engine, cheap_summaries):
    """Control: the identical final request and anchor on a fresh engine."""
    engine = _r4_session(make_engine)
    old, mid = _r4_transcript()
    newest = _turn_of(32_004)
    second = [*old, mid, {"role": "assistant", "content": "done"}, newest]
    figure = count_messages_tokens(second) + _R4_DRIFT

    result = _r4_final_request(engine, second, figure)

    assert isinstance(result, list)
    assert engine.last_compression_status == "compacted"
    assert engine.get_status()["oversized_turn"] is None


def test_two_usage_anchors_genuinely_oversized_turn_is_still_refused(
    make_engine, cheap_summaries
):
    """Same warm two-anchor sequence, but the newest turn alone exceeds the
    budget: still refused, for its own size only, with the gap reported."""
    engine = _r4_session(make_engine)
    old, mid = _r4_transcript()
    first = [*old, mid]
    first_figure = count_messages_tokens(old) + _R4_DRIFT + count_messages_tokens([mid])
    engine.should_compress(first_figure)
    engine.should_compress_preflight(first)
    engine.update_from_response({"prompt_tokens": first_figure, "completion_tokens": 1})

    newest = _turn_of(48_001)
    second = [*first, {"role": "assistant", "content": "done"}, newest]
    figure = first_figure + count_messages_tokens(second[len(first):])
    with pytest.raises(OversizedTurnError) as caught:
        _r4_final_request(engine, second, figure)

    error = caught.value
    assert error.overage_tokens == 1
    assert error.host_gap_tokens == 0
    assert error.observed_host_gap_tokens == _R4_DRIFT
    assert error.overhead_known is False


# P2-2: cooldown admission state is scoped to one request.

# The review's fixed overhead (20,024) is carried by the leading system
# prompt: overhead the guard can attribute.
_COOLDOWN_OVERHEAD = 20_024


def _cooldown_system():
    return _system_of(_COOLDOWN_OVERHEAD)


def _cooldown_engine(make_engine, monkeypatch, summaries):
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    monkeypatch.setattr(
        escalation, "_invoke_summary_llm_chain", lambda *a, **kw: summaries.append(1) or "S."
    )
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
    history = [_cooldown_system(), _user("small prior request"), {"role": "assistant", "content": "ok"}]
    engine.update_from_response({"prompt_tokens": 30, "completion_tokens": 1})
    engine.ingest(history)  # what the registered post_llm_call hook does
    assert engine._active_replay_view_pending_send is False

    messages = [*history, _turn_of(32_005)]
    figure = count_messages_tokens(messages)
    assert engine.should_compress(figure) is True
    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=figure)
    assert caught.value.overhead_tokens == _COOLDOWN_OVERHEAD
    assert summaries == []


def test_cooldown_refusal_does_not_spend_the_next_attempts_admission_pass(
    make_engine, monkeypatch
):
    """Round 3 P2-2 (2): the same refused request sent again in one cooldown is
    checked again; the first refusal does not leave the pass spent."""
    summaries = []
    engine = _cooldown_engine(make_engine, monkeypatch, summaries)
    history = [_cooldown_system(), _user("small prior request"), {"role": "assistant", "content": "ok"}]
    messages = [*history, _turn_of(32_005)]
    figure = count_messages_tokens(messages)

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
    figure = 32_005 + _COOLDOWN_OVERHEAD
    assert engine.should_compress(figure) is True
    with pytest.raises(OversizedTurnError):
        engine.compress([_cooldown_system(), _turn_of(32_005)], current_tokens=figure)
    assert engine.get_status()["oversized_turn"] is not None

    engine.begin_turn_request()
    assert engine.should_compress(500 + _COOLDOWN_OVERHEAD) is False  # small turn fits
    engine.update_from_response({"prompt_tokens": 600, "completion_tokens": 3})
    status = engine.get_status()
    assert status["oversized_turn"] is None
    assert status["overflow_recovery_failed"] is False
    assert engine.last_compression_status != "input_too_large"


def test_usage_less_response_also_ends_the_request(make_engine, monkeypatch):
    summaries = []
    engine = _cooldown_engine(make_engine, monkeypatch, summaries)
    figure = 32_005 + _COOLDOWN_OVERHEAD
    assert engine.should_compress(figure) is True
    with pytest.raises(OversizedTurnError):
        engine.compress([_cooldown_system(), _turn_of(32_005)], current_tokens=figure)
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
def test_physical_window_fallback_charges_fixed_overhead(make_engine, caplog, delta, raises):
    """16,000 window, 2,000 fixed overhead: 14,000 fits, 14,001 is refused.

    Round 2 dropped overhead on this path, so a 15,005 turn with 2,000 of
    overhead (17,005 in a 16,000 window) came back ``noop``.
    """
    engine = make_engine(context_length=16_000)
    system = _system_of(2_000)
    with caplog.at_level("WARNING"):
        messages = [system, _turn_of(14_000 + delta)]
        if raises:
            with pytest.raises(OversizedTurnError) as caught:
                engine.compress(messages, current_tokens=count_messages_tokens(messages))
            error = caught.value
            assert error.overage_tokens == 1
            assert error.overhead_tokens == 2_000
            assert error.budget_basis == "margin_leaves_no_budget"
            assert error.provider_budget == 16_000
        else:
            engine.compress(messages, current_tokens=count_messages_tokens(messages))
            assert engine.last_compression_status != "input_too_large"
    guard = engine.get_status()["oversized_turn_guard"]
    assert guard["reason"] == "margin_leaves_no_budget"
    assert guard["configured_budget"] == 0
    assert "configuration is invalid" in caplog.text


def test_physical_window_fallback_review_case_15005_plus_2000(make_engine):
    engine = make_engine(context_length=16_000)
    messages = [_system_of(2_000), _turn_of(15_005)]
    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=count_messages_tokens(messages))
    assert caught.value.overage_tokens == 1_005


def test_physical_window_fallback_does_not_charge_an_unattributed_gap(make_engine):
    """Control: the same 2,000 only as a gap in the host figure is not charged."""
    engine = make_engine(context_length=16_000)
    newest = _turn_of(15_005)
    engine.compress([newest], current_tokens=15_005 + 2_000)
    assert engine.last_compression_status != "input_too_large"
    with pytest.raises(OversizedTurnError) as caught:
        engine.compress([_turn_of(16_001)], current_tokens=16_001 + 2_000)
    assert caught.value.overage_tokens == 1
    assert caught.value.observed_host_gap_tokens == 2_000
