"""Offline regressions for the gate, L3, and quality sidecar on 2f98be6.

Findings 5, 6 and 7 are fixed and their tests run normally. Finding 8 (an
oversized newest user turn) is fixed by the split-input guard in
``oversized_turn.py``; its former strict xfail now asserts that guard.
"""

import copy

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
from hermes_lcm.externalize import load_externalized_payload
from hermes_lcm.ingest_protection import extract_all_externalized_payload_refs
from hermes_lcm.oversized_turn import (
    OVERSIZED_TURN_MIN_MARGIN_TOKENS,
    OversizedTurnError,
)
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
        pytest.param(10, id="stale"),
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


@pytest.mark.parametrize(
    "input_tokens",
    [
        pytest.param(400, id="below-limit"),
        pytest.param(2000, id="at-limit"),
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


def test_doctor_reports_orphan_quality_rows_with_dedicated_guidance(make_engine):
    import json

    from hermes_lcm.tools import lcm_doctor

    engine = make_engine(context_length=1000)
    dag = engine._dag
    node = SummaryNode(session_id="verification", depth=0, summary="Degraded", token_count=2)
    dag.add_node(node)
    dag.mark_node_degraded(node.node_id, level=3)
    # Simulate a row left behind by a build without the cascade.
    with dag.connection as conn:
        conn.execute("DELETE FROM summary_nodes WHERE node_id = ?", (node.node_id,))
    assert dag.count_degraded_nodes() == 0
    assert dag.count_orphan_quality_rows() == 1
    payload = json.loads(lcm_doctor({}, engine=engine))
    check = next(c for c in payload["checks"] if c["check"] == "degraded_summaries")
    assert check["status"] == "warn"
    assert check["detail"]["orphan_quality_rows"] == 1
    guidance = next(g for g in payload["guidance"] if g["check"] == "degraded_summaries")
    assert "lcm_summary_quality" in guidance["operator_action"]
    assert guidance["warning_only"] is True


def test_current_quality_schema_still_classifies_as_interim(make_engine):
    from hermes_lcm.db_bootstrap import verify_summary_quality_schema

    dag = make_engine(context_length=1000)._dag
    node = SummaryNode(session_id="verification", depth=0, summary="Degraded", token_count=2)
    dag.add_node(node)
    dag.mark_node_degraded(node.node_id, level=3)
    conn = dag.connection
    assert verify_summary_quality_schema(conn) == []
    with conn:
        conn.execute("UPDATE metadata SET value = '6' WHERE key = 'schema_version'")
    assert classify_version_mismatch(conn) == VERSION_MISMATCH_INTERIM_STAMP
    with conn:
        conn.execute("UPDATE metadata SET value = '5' WHERE key = 'schema_version'")


def test_l3_target_never_exceeds_configured_ceiling():
    text = " red" * 10_000
    result = escalation._deterministic_truncate(
        text, escalation._l3_target_tokens(text, count_tokens(text), 2000)
    )
    assert count_tokens(result) <= 2000
    # The helper itself keeps pass-through semantics for other callers.
    short = " red" * 10
    assert escalation._deterministic_truncate(short, 2000) == short


def test_l3_keeps_compact_externalized_pointer_intact():
    pointer = "[Externalized tool output: kind=tool_result; chars=100000; ref=abc_1a2b.json]"
    # Serialization already shrank a 25k-token tool output to this pointer;
    # L3 must size from source_tokens and leave the pointer whole.
    target = escalation._l3_target_tokens(pointer, 25_000, 2000)
    assert escalation._deterministic_truncate(pointer, target) == pointer


def test_quality_sidecar_with_unknown_trigger_is_genuinely_newer(make_engine):
    dag = make_engine(context_length=1000)._dag
    node = SummaryNode(session_id="verification", depth=0, summary="Degraded", token_count=2)
    dag.add_node(node)
    dag.mark_node_degraded(node.node_id, level=3)
    conn = dag.connection
    with conn:
        conn.execute("UPDATE metadata SET value = '6' WHERE key = 'schema_version'")
        conn.execute(
            f"CREATE TRIGGER lcm_summary_quality_future AFTER DELETE ON {SUMMARY_QUALITY_TABLE} "
            "BEGIN SELECT 1; END"
        )
    assert classify_version_mismatch(conn) == VERSION_MISMATCH_GENUINELY_NEWER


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
def test_fresh_tail_60k_does_not_allow_oversize_prompt(make_engine, reserve):
    """#8: a newest user turn that cannot fit raises instead of passing through.

    Before the split-input guard this returned the 510k-token turn unchanged
    (reserve 0: noop; reserve 20k: ``overflow_recovery_failed`` but still
    returned). Now compress() refuses with OversizedTurnError and leaves the
    user's text untouched.
    """
    context_length = 500_000
    engine = _overflow_engine(make_engine, tail_limit=60_000, reserve=reserve)
    newest = {"role": "user", "content": " red" * 510_000}
    system = {"role": "system", "content": "System instruction"}
    messages = [system, newest]
    snapshot = copy.deepcopy(messages)
    margin = max(reserve, OVERSIZED_TURN_MIN_MARGIN_TOKENS)
    budget = context_length - margin
    assert count_messages_tokens([newest]) > context_length

    # The host only calls compress() when preflight asks for it, so the guard
    # must ask even when no assembly cap is configured (reserve 0).
    assert engine.should_compress_preflight(messages) is True

    input_tokens = count_messages_tokens(messages)
    with pytest.raises(OversizedTurnError) as caught:
        engine.compress(messages, current_tokens=input_tokens)
    error = caught.value

    newest_tokens = count_messages_tokens([newest])
    overhead = count_messages_tokens([system])
    assert error.code == "lcm_input_too_large"
    assert error.provider_budget == budget
    assert error.reserve_tokens == margin
    assert error.context_length == context_length
    assert error.newest_turn_tokens == newest_tokens
    assert error.overhead_tokens == overhead
    # Only the listed system message is overhead; the host figure here is a
    # first, unproven estimate, so nothing beyond it is charged.
    assert error.overhead_known is False
    assert error.overage_tokens == newest_tokens + overhead - budget
    assert error.message_index == 1
    assert f"{error.overage_tokens:,} tokens over" in str(error)
    assert messages == snapshot and messages[1] is newest
    assert engine.last_compression_status == "input_too_large"
    status = engine.get_status()
    assert status["overflow_recovery_failed"] is True
    assert status["oversized_turn"]["overage_tokens"] == error.overage_tokens
    # The refused turn is stored: the raw row (or its byte-exact externalized
    # payload) equals the original text, and every input row has a store row.
    rows = engine._store.get_session_messages("verification")
    assert len(rows) == len(messages)
    by_id = {row["store_id"]: row for row in rows}
    assert error.store_id in by_id
    stored = by_id[error.store_id]["content"]
    refs = extract_all_externalized_payload_refs(stored)
    if refs:
        stored = load_externalized_payload(
            refs[0], config=engine._config, hermes_home=engine._hermes_home
        )["content"]
    assert stored == newest["content"]
