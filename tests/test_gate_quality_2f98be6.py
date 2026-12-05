"""Offline regressions for the gate, L3, and quality sidecar on 2f98be6.

Strict xfails assert the desired behavior. Run with --runxfail to see the
failures on the verification branch; remove each mark when fixing its cause.
"""

import pytest

from hermes_lcm import escalation
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SUMMARY_QUALITY_TABLE, SummaryDAG, SummaryNode
from hermes_lcm.db_bootstrap import (
    VERSION_MISMATCH_GENUINELY_NEWER,
    VERSION_MISMATCH_INTERIM_STAMP,
    classify_version_mismatch,
)
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_messages_tokens, count_tokens


@pytest.fixture
def make_engine(tmp_path):
    engines = []

    def make(*, context_length, **settings):
        engine = LCMEngine(
            config=LCMConfig(
                database_path=str(tmp_path / f"probe-{len(engines)}.db"), **settings
            ),
            hermes_home=str(tmp_path),
        )
        engines.append(engine)
        engine.on_session_start(
            "verification", platform="cli", context_length=context_length
        )
        return engine

    yield make
    for engine in engines:
        engine.shutdown()


@pytest.mark.parametrize(
    "observed",
    [
        pytest.param(
            10,
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="#5: a stale positive count vetoes a leaf pass",
            ),
            id="stale",
        ),
        pytest.param(None, id="no-observation"),
    ],
)
def test_eligible_leaf_compacts_when_counted_prompt_exceeds_threshold(
    make_engine,
    monkeypatch,
    observed,
):
    engine = make_engine(
        context_length=1000,
        context_threshold=0.5,
        fresh_tail_count=1,
        leaf_chunk_tokens=100,
    )
    monkeypatch.setattr(
        escalation, "_invoke_summary_llm_chain", lambda *a, **kw: "Short summary."
    )
    messages = [
        {"role": "user", "content": " red" * 350},
        {"role": "assistant", "content": " blue" * 350},
        {"role": "user", "content": "Fresh question"},
    ]
    counted = count_messages_tokens(messages)
    assert observed is None or observed < engine.threshold_tokens
    assert counted > engine.threshold_tokens
    preflight = engine.should_compress_preflight(messages)
    result = engine.compress(messages, current_tokens=observed)
    nodes = engine._dag.get_session_nodes("verification")
    evidence = (
        f"observed={observed}, counted={counted}, threshold={engine.threshold_tokens}, preflight={preflight}, "
        f"status={engine.last_compression_status}, reason={engine.last_compression_noop_reason!r}, "
        f"nodes={len(nodes)}, before={len(messages)}, after={len(result)}"
    )
    print(evidence)
    assert nodes and count_messages_tokens(result) < counted, evidence


_L3_NO_PROGRESS = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#6: L3 returns the source unchanged",
)


@pytest.mark.parametrize(
    "input_tokens",
    [
        pytest.param(400, marks=_L3_NO_PROGRESS, id="below-limit"),
        pytest.param(2000, marks=_L3_NO_PROGRESS, id="at-limit"),
        pytest.param(2200, id="above-limit"),
    ],
)
def test_l3_fallback_shrinks_even_when_source_is_at_or_below_limit(
    monkeypatch, input_tokens
):
    ceiling = 2000
    # A repeat is one token with cl100k_base, and the four-char estimator
    # counts one extra for this string. Use real LCM counts in either setup.
    text = " red" * input_tokens
    if count_tokens(text) != input_tokens:
        text = " red" * (input_tokens - 1)
    assert count_tokens(text) == input_tokens
    monkeypatch.setattr(escalation, "_invoke_summary_llm_chain", lambda *a, **kw: None)
    result, level = escalation.summarize_with_escalation(
        text,
        source_tokens=input_tokens,
        token_budget=500,
        l3_truncate_tokens=ceiling,
    )
    output_tokens = count_tokens(result)
    print(
        f"level={level}, limit={ceiling}, input={input_tokens}, output={output_tokens}, "
        f"identical={result == text}"
    )
    assert level == 3
    assert 0 < output_tokens <= ceiling
    assert output_tokens < input_tokens


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="#7: node deletion leaks a quality row"
)
def test_delete_node_batch_removes_only_deleted_nodes_quality_rows(make_engine):
    engine = make_engine(context_length=1000)
    dag = engine._dag
    nodes = []
    for session in ("verification", "control"):
        node = SummaryNode(
            session_id=session, depth=0, summary="Degraded summary", token_count=3
        )
        dag.add_node(node)
        dag.mark_node_degraded(node.node_id, level=3)
        nodes.append(node)

    removed, retained = nodes
    conn = dag.connection
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        deleted = SummaryDAG.delete_node_batch(conn, [removed.session_id])
    remaining = [
        row[0]
        for row in conn.execute(
            f"SELECT node_id FROM {SUMMARY_QUALITY_TABLE} ORDER BY node_id",
        )
    ]
    evidence = f"deleted={deleted}, quality_rows_remaining={remaining}, live_degraded={dag.count_degraded_nodes()}"
    print(evidence)
    assert deleted == [removed.node_id]
    assert dag.get_node(removed.node_id) is None
    assert remaining == [retained.node_id], evidence


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#7: classifier ignores the quality schema shape",
)
def test_newer_quality_schema_is_not_classified_as_interim(make_engine):
    dag = make_engine(context_length=1000)._dag
    node = SummaryNode(
        session_id="verification", depth=0, summary="Degraded summary", token_count=3
    )
    dag.add_node(node)
    dag.mark_node_degraded(node.node_id, level=3)
    conn = dag.connection
    with conn:
        conn.execute("UPDATE metadata SET value = '6' WHERE key = 'schema_version'")
        assert classify_version_mismatch(conn) == VERSION_MISMATCH_INTERIM_STAMP
        conn.execute(
            f"ALTER TABLE {SUMMARY_QUALITY_TABLE} ADD COLUMN future_quality_score REAL"
        )
    classification = classify_version_mismatch(conn)
    print(f"future quality column on stamped schema 6: classification={classification}")
    assert classification == VERSION_MISMATCH_GENUINELY_NEWER


def _overflow_engine(make_engine, *, tail_limit, reserve=0):
    return make_engine(
        context_length=500_000,
        context_threshold=0.85,
        fresh_tail_count=32,
        fresh_tail_max_tokens=tail_limit,
        leaf_chunk_tokens=20_000,
        dynamic_leaf_chunk_enabled=True,
        dynamic_leaf_chunk_max=40_000,
        reserve_tokens_floor=reserve,
        large_output_externalization_enabled=True,
        large_output_externalization_threshold_chars=40_000,
    )


def test_fresh_tail_60k_exposes_multi_turn_backlog_for_compaction(
    make_engine, monkeypatch
):
    monkeypatch.setattr(
        escalation, "_invoke_summary_llm_chain", lambda *a, **kw: "Short summary."
    )
    messages = [{"role": "system", "content": "System instruction"}] + [
        {
            # Consecutive user turns isolate fresh-tail pressure from the
            # independent low-entropy assistant-output quarantine.
            "role": "user",
            "content": f"Turn {i}." + " red" * 20_000,
        }
        for i in range(27)
    ]
    input_tokens = count_messages_tokens(messages)
    assert input_tokens > 500_000
    unbounded = _overflow_engine(make_engine, tail_limit=0)
    bounded = _overflow_engine(make_engine, tail_limit=60_000)
    old_result = unbounded.compress(messages, current_tokens=input_tokens)
    live_result = bounded.compress(messages, current_tokens=input_tokens)
    old_tokens, live_tokens = map(count_messages_tokens, (old_result, live_result))
    print(
        f"multi-turn input={input_tokens}, tail_limit=0 output={old_tokens}, "
        f"tail_limit=60000 output={live_tokens}"
    )
    # The probe without a cap is evidence, not required regression behavior.
    assert live_tokens <= 500_000
    assert messages[-1] in live_result


@pytest.mark.parametrize("reserve", [0, 20_000], ids=["yaml-defaults", "with-reserve"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#8: newest user message alone exceeds usable context",
)
def test_fresh_tail_60k_does_not_allow_oversize_prompt(make_engine, reserve):
    context_length = 500_000
    engine = _overflow_engine(make_engine, tail_limit=60_000, reserve=reserve)
    newest = {"role": "user", "content": " red" * 510_000}
    messages = [{"role": "system", "content": "System instruction"}, newest]
    budget = context_length - reserve
    assert count_messages_tokens([newest]) > context_length
    preflight = engine.should_compress_preflight(messages)
    input_tokens = count_messages_tokens(messages)
    result = engine.compress(messages, current_tokens=input_tokens)
    result_tokens = count_messages_tokens(result)
    evidence = (
        f"tail_limit=60000, reserve={reserve}, budget={budget}, preflight={preflight}, "
        f"input={input_tokens}, output={result_tokens}, "
        f"newest_preserved={newest in result}, status={engine.last_compression_status}, "
        f"recovery_failed={engine.get_status()['overflow_recovery_failed']}"
    )
    print(evidence)
    assert result_tokens <= budget, evidence
