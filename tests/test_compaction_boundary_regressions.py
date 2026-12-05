"""Regression probes for lossless compaction and stable provider replay."""
from copy import deepcopy
import json

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.ingest_protection import _refs_for_externalized_integrity_scan


@pytest.fixture
def engine(tmp_path):
    instance = LCMEngine(
        config=LCMConfig(database_path=str(tmp_path / "lcm.db")),
        hermes_home=str(tmp_path),
    )
    instance._session_id = "boundary-regression"
    try:
        yield instance
    finally:
        instance.shutdown()


@pytest.mark.parametrize("partial", [False, True])
def test_contiguous_parallel_results_preserve_payloads(engine, partial):
    calls = [{"id": name, "type": "function", "function": {"name": "probe", "arguments": "{}"}}
             for name in ("a", "b", "c")]
    messages = [{"role": "assistant", "content": "", "tool_calls": calls},
                {"role": "tool", "tool_call_id": "b", "content": "REAL_B"},
                {"role": "tool", "tool_call_id": "a", "content": "REAL_A"}]
    if not partial:
        messages.append({"role": "tool", "tool_call_id": "c", "content": "REAL_C"})
    messages.extend([
        {"role": "tool", "tool_call_id": "b", "content": "DUPLICATE"},
        {"role": "tool", "tool_call_id": "unknown", "content": "ORPHAN"},
        {"role": "user", "content": "Continue"},
    ])
    original = deepcopy(messages)
    result = engine._sanitize_active_context_messages(messages)
    assert messages == original
    tools = [row for row in result if row["role"] == "tool"]
    assert [row["tool_call_id"] for row in tools] == ["a", "b", "c"]
    assert [row["content"] for row in tools[:2]] == ["REAL_A", "REAL_B"]
    assert tools[2]["content"] == (
        "[Result from earlier conversation — see context summary above]" if partial else "REAL_C"
    )


@pytest.mark.parametrize("count", [101, 1001])
def test_assembly_enumerates_complete_frontier_before_budget(engine, count):
    nodes = []
    for index in range(count):
        node = SummaryNode(
            session_id=engine._session_id, depth=0,
            summary=f"CANARY_{index}_END", token_count=2,
            source_ids=[], source_type="messages", created_at=float(index),
        )
        engine._dag.add_node(node)
        nodes.append(node)
    first = engine._assemble_context(None, [{"role": "user", "content": "Current turn"}])
    first_summary = "\n".join(row.get("content", "") for row in first)
    assert all(f"CANARY_{index}_END" in first_summary for index in range(count))
    # Parent beyond the default depth-discovery limit; its children must not
    # appear again. An unreferenced foreign-session parent must not hide a node.
    parent = SummaryNode(
        session_id=engine._session_id, depth=1, summary="ARC_CANARY_END",
        token_count=2, source_ids=[nodes[0].node_id], source_type="nodes", created_at=2000.0,
    )
    engine._dag.add_node(parent)
    foreign = SummaryNode(
        session_id="other", depth=1, summary="foreign", token_count=2,
        source_ids=[nodes[1].node_id], source_type="nodes", created_at=2001.0,
    )
    engine._dag.add_node(foreign)
    result = engine._assemble_context(None, [{"role": "user", "content": "Current turn"}])
    summary = "\n".join(row.get("content", "") for row in result)
    assert "ARC_CANARY_END" in summary
    assert "CANARY_0_END" not in summary
    for index in range(1, count):
        assert f"CANARY_{index}_END" in summary
    assert summary.index("ARC_CANARY_END") < summary.index("CANARY_1_END")
    assert len(engine._summary_frontier_nodes()) == count


@pytest.mark.parametrize("estimates", [[], [1], [1, 2, 3]])
@pytest.mark.parametrize("protected", [False, True])
def test_batch_estimate_mismatch_is_rejected_before_any_write(engine, estimates, protected):
    messages = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    append = engine._store._append_protected_batch if protected else engine._store.append_batch
    with pytest.raises(ValueError, match="token_estimates"):
        append(engine._session_id, messages, estimates)
    assert engine._store.get_session_messages(engine._session_id) == []


def test_batch_none_estimates_preserves_all_messages(engine):
    messages = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    assert len(engine._store.append_batch(engine._session_id, messages)) == 2


def test_malformed_null_parent_does_not_hide_unrelated_frontier(engine):
    leaf = SummaryNode(session_id=engine._session_id, depth=0, summary="NULL_CANARY_END",
                       token_count=2, source_ids=[], source_type="messages")
    engine._dag.add_node(leaf)
    malformed = SummaryNode(session_id=engine._session_id, depth=1, summary="malformed parent",
                            token_count=2, source_ids=[None], source_type="nodes")
    engine._dag.add_node(malformed)
    assert {node.node_id for node in engine._summary_frontier_nodes()} == {leaf.node_id, malformed.node_id}
    result = engine._assemble_context(None, [{"role": "user", "content": "Current turn"}])
    assert any("NULL_CANARY_END" in row.get("content", "") for row in result)


@pytest.mark.parametrize("encoded", [False, True])
@pytest.mark.parametrize("escaped_newlines", [False, True])
def test_integrity_ignores_pytest_repr_but_keeps_real_nested_refs(encoded, escaped_newlines):
    ref = "20260908_213843_ingest_payload_content_36ed5b3ca06a_18d37646c4fe8248.json"
    placeholder = f"[Externalized LCM ingest payload: kind=ingest_payload; field=content; ref={ref}]"
    log = "assert content.startswith('[Externalized payload: kind=media_payload;')\n"
    log += "E    +  where 'see image " + placeholder + "'.startswith = assertion\n"
    if escaped_newlines:
        log = log.replace("\n", "\\n")
    if encoded:
        log = json.dumps({"output": log, "exit_code": 1})
    assert _refs_for_externalized_integrity_scan(log, role="tool", field="content") == []
    assert _refs_for_externalized_integrity_scan(placeholder, role="tool", field="content") == [ref]
    assert _refs_for_externalized_integrity_scan(
        json.dumps({"output": "see image " + placeholder}), role="tool", field="content"
    ) == [ref]


@pytest.mark.parametrize("phase", ["before_dispatch", "during_summary"])
def test_host_cancelled_dispatch_does_not_publish_frontier(tmp_path, monkeypatch, phase):
    from types import SimpleNamespace
    pytest.importorskip("agent.conversation_compression", reason="needs the hermes-agent host")
    from agent.auxiliary_client import AuxiliaryExplicitCancellation
    from agent.conversation_compression import (
        CompressionCommitFence, _claim_compressor_attempt, _run_summary_dispatch,
    )
    engine = LCMEngine(
        config=LCMConfig(database_path=str(tmp_path / "cancel.db"),
                         fresh_tail_count=2, leaf_chunk_tokens=1),
        hermes_home=str(tmp_path),
    )
    engine.on_session_start("cancel", conversation_id="cancel-conversation", context_length=200_000)
    fence = CompressionCommitFence()
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"raw-{i}"}
                for i in range(8)]
    if phase == "before_dispatch":
        fence.cancel_before_commit()

    def summary(chunk, **kwargs):
        fence.cancel_before_commit()
        return chunk, 100, "bounded mechanical summary", 1, 0

    monkeypatch.setattr(engine, "_summarize_leaf_chunk_with_rescue", summary)
    agent = SimpleNamespace(context_compressor=engine, session_id="cancel")
    try:
        kwargs = dict(commit_fence=fence, attempt_generation=_claim_compressor_attempt(engine),
                      hard_cancel_event=None)
        if phase == "before_dispatch":
            assert _run_summary_dispatch(agent, messages, engine.compress, {"force": True}, **kwargs) == messages
        else:
            with pytest.raises(AuxiliaryExplicitCancellation):
                _run_summary_dispatch(agent, messages, engine.compress, {"force": True}, **kwargs)
        assert engine._dag.get_session_node_count("cancel") == 0
        assert engine._last_compacted_store_id == 0
        assert engine._lifecycle.get_by_conversation("cancel-conversation").current_frontier_store_id == 0
    finally:
        engine.shutdown()
    restarted = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "cancel.db")), hermes_home=str(tmp_path))
    try:
        restarted.on_session_start("cancel", conversation_id="cancel-conversation", context_length=200_000)
        assert restarted._last_compacted_store_id == 0
        assert restarted._dag.get_session_node_count("cancel") == 0
    finally:
        restarted.shutdown()


def test_cancelled_worker_cannot_publish_after_successor_dispatch(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace
    pytest.importorskip("agent.conversation_compression", reason="needs the hermes-agent host")
    from agent.auxiliary_client import AuxiliaryExplicitCancellation
    from agent.conversation_compression import (
        CompressionCommitFence, _claim_compressor_attempt, _run_summary_dispatch,
    )
    engine = LCMEngine(
        config=LCMConfig(database_path=str(tmp_path / "successor.db"),
                         fresh_tail_count=2, leaf_chunk_tokens=1),
        hermes_home=str(tmp_path),
    )
    engine.on_session_start("successor", conversation_id="successor-conversation", context_length=200_000)
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"raw-{i}"}
                for i in range(8)]
    old_started, release_old, successor_started = Event(), Event(), Event()
    old_fence, new_fence = CompressionCommitFence(), CompressionCommitFence()
    agent = SimpleNamespace(context_compressor=engine, session_id="successor")

    def summary(chunk, **kwargs):
        if not old_started.is_set():
            old_started.set()
            assert release_old.wait(5), "test failed to release old summarizer"
        return chunk, 100, "bounded mechanical summary", 1, 0

    monkeypatch.setattr(engine, "_summarize_leaf_chunk_with_rescue", summary)

    def dispatch(fence, generation, successor=False):
        def compress(messages, **kwargs):
            if successor:
                successor_started.set()
            return engine.compress(messages, **kwargs)
        return _run_summary_dispatch(
            agent, messages, compress, {"force": True}, commit_fence=fence,
            attempt_generation=generation, hard_cancel_event=None,
        )

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            old = pool.submit(dispatch, old_fence, _claim_compressor_attempt(engine))
            try:
                assert old_started.wait(5)
                old_fence.cancel_before_commit()
                new = pool.submit(dispatch, new_fence, _claim_compressor_attempt(engine), True)
                assert successor_started.wait(5)
            finally:
                release_old.set()
            with pytest.raises(AuxiliaryExplicitCancellation):
                old.result(timeout=5)
            assert new.result(timeout=5) != messages
        nodes = engine._dag.get_session_frontier("successor")
        assert nodes
        source_ids = [source_id for node in nodes for source_id in node.source_ids]
        assert len(source_ids) == len(set(source_ids))
        assert engine._lifecycle.get_by_conversation("successor-conversation").current_frontier_store_id > 0
        assert not hasattr(engine._compaction_attempt_context, "cancel_check")
    finally:
        release_old.set()
        engine.shutdown()
