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
    HOST_ESTIMATE_HISTORY_DRIFT_DIVISOR,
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
def test_no_budget_left_disables_the_guard_visibly(make_engine, caplog, context_length, reserve):
    """A reserve at/above the window is not silently dropped: the guard reports it."""
    engine = make_engine(context_length=context_length, reserve_tokens_floor=reserve)
    messages = [SYSTEM, _user("word " * 5_000)]

    with caplog.at_level("WARNING"):
        engine.compress(messages, current_tokens=count_messages_tokens(messages))
        engine.compress(messages, current_tokens=count_messages_tokens(messages))

    assert engine.last_compression_status != "input_too_large"
    guard = engine.get_status()["oversized_turn_guard"]
    assert guard["enabled"] is False
    assert guard["reason"] == "margin_leaves_no_budget"
    assert guard["margin_tokens"] == max(reserve, 16_000)
    assert guard["provider_budget"] == context_length - max(reserve, 16_000) <= 0
    warnings = [r for r in caplog.records if "oversized-turn guard inactive" in r.getMessage()]
    assert len(warnings) == 1  # once per configuration, not every turn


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
    request bigger than the whole window through as ``noop``.
    """
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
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
    assert error.history_drift_allowance_tokens == 0  # nothing compactable was counted
    assert error.overhead_known is True
    assert error.overhead_source == "listed+host_estimate"
    assert error.provider_budget == 48_000
    assert error.overage_tokens == newest_tokens + host_gap - 48_000
    assert engine.get_status()["oversized_turn"]["host_gap_tokens"] == host_gap


def test_large_host_overhead_boundary(make_engine):
    """With 30,000 of host overhead, budget-overhead fits and one more token does not."""
    engine = make_engine(context_length=64_000, reserve_tokens_floor=16_000)
    host_gap = 30_000
    fits = _turn_of(48_000 - host_gap)
    engine.compress([fits], current_tokens=count_message_tokens(fits) + host_gap)
    assert engine.last_compression_status != "input_too_large"

    over = _turn_of(48_000 - host_gap + 1)
    with pytest.raises(OversizedTurnError) as caught:
        engine.compress([over], current_tokens=count_message_tokens(over) + host_gap)
    assert caught.value.overage_tokens == 1


def test_host_estimate_drift_on_history_is_not_fixed_overhead(make_engine, cheap_summaries):
    """Drift on compactable history comes off the gap, nothing else does."""
    engine = make_engine(context_length=200_000, leaf_chunk_tokens=20_000)
    backlog = [_user(f"Turn {i}." + " red" * 20_000) for i in range(4)]
    newest = _turn_of(140_000)
    messages = [SYSTEM, *backlog, newest]
    history_tokens = count_messages_tokens(backlog)
    allowance = -(-history_tokens // HOST_ESTIMATE_HISTORY_DRIFT_DIVISOR)
    real_overhead = 50_000
    # The host's estimator overcounts the history by exactly the allowance.
    current_tokens = count_messages_tokens(messages) + allowance + real_overhead

    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=current_tokens)

    error = caught.value
    assert error.host_gap_tokens == allowance + real_overhead
    assert error.history_drift_allowance_tokens == allowance
    assert error.overhead_tokens == count_message_tokens(SYSTEM) + real_overhead
    # Without the drift share it would still be refused, with exactly that much more overhead.
    assert error.overage_tokens == 140_000 + count_message_tokens(SYSTEM) + real_overhead - 184_000


def test_host_figure_that_leaves_no_room_for_any_message_is_not_charged(make_engine):
    """A host figure bigger than the budget by itself is stale, not overhead."""
    engine = make_engine(context_length=64_000)
    messages = [SYSTEM, _user("hello")]

    engine.compress(messages, current_tokens=500_000)

    assert engine.last_compression_status != "input_too_large"
    error = find_oversized_newest_turn(
        [SYSTEM, _user("word " * 60_000)],
        current_tokens=500_000,
        context_length=64_000,
        reserve_tokens_floor=0,
        tokenizer="estimate",
    )
    assert error is not None
    assert error.overhead_source == "listed;host_estimate_rejected"
    assert error.overhead_known is False
    assert error.overhead_tokens == count_message_tokens(SYSTEM)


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


def test_cooldown_should_compress_alone_reads_only_a_fresh_view(make_engine):
    engine = make_engine(context_length=64_000)
    big = [_user("word " * 65_000)]
    _start_boundary_cooldown(engine)
    # Nothing ingested yet: no view, so no request.
    assert engine.should_compress(70_000) is False
    engine._ingest_messages(big)
    assert engine.should_compress(70_000) is True
    with pytest.raises(OversizedTurnError):
        engine.compress(big, current_tokens=70_000)
    # The view was consumed by compress(); a later call does not re-trigger.
    assert engine.should_compress(70_000) is False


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
