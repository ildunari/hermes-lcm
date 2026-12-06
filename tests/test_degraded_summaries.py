"""Degraded (deterministic L3 fallback) summary nodes are persisted, surfaced,
and re-summarized later in a bounded way."""

import json

import hermes_lcm.engine as lcm_engine
import hermes_lcm.tools as lcm_tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SUMMARY_QUALITY_TABLE
from hermes_lcm.db_bootstrap import classify_version_mismatch, VERSION_MISMATCH_INTERIM_STAMP
from hermes_lcm.engine import LCMEngine
from hermes_lcm.escalation import summarize_with_escalation


def _engine(tmp_path, **overrides):
    config = LCMConfig(
        database_path=str(tmp_path / "degraded.db"),
        fresh_tail_count=1,
        leaf_chunk_tokens=10,
        **overrides,
    )
    engine = LCMEngine(config=config)
    engine.on_session_start("deg-session", platform="cli", context_length=200_000)
    return engine


def _messages(tag):
    return [
        {"role": "user", "content": f"old {tag} question " + "q" * 400},
        {"role": "assistant", "content": f"old {tag} answer " + "a" * 400},
        {"role": "user", "content": f"fresh {tag}"},
    ]


def test_default_l3_truncate_tokens_raised():
    assert LCMConfig().l3_truncate_tokens == 2000
    import inspect

    assert inspect.signature(summarize_with_escalation).parameters["l3_truncate_tokens"].default == 2000


def test_l3_fallback_node_is_marked_degraded_and_surfaced(tmp_path, monkeypatch):
    engine = _engine(tmp_path, degraded_summary_repair_enabled=False)
    try:
        monkeypatch.setattr(
            lcm_engine, "summarize_with_escalation", lambda **kw: ("truncated text", 3)
        )
        engine.compress(_messages("one"), force=True)
        nodes = engine._dag.get_session_nodes("deg-session")
        assert len(nodes) == 1
        assert engine._dag.is_node_degraded(nodes[0].node_id)
        assert engine._dag.count_degraded_nodes("deg-session") == 1

        status = json.loads(lcm_tools.lcm_status({}, engine=engine))
        assert status["dag"]["degraded_nodes"] == 1
        doctor = json.loads(lcm_tools.lcm_doctor({}, engine=engine))
        check = next(c for c in doctor["checks"] if c["check"] == "degraded_summaries")
        assert check["status"] == "warn"
        assert check["detail"]["degraded_nodes_total"] == 1
    finally:
        engine.shutdown()


def test_successful_summary_is_not_marked_and_doctor_passes(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    try:
        monkeypatch.setattr(
            lcm_engine, "summarize_with_escalation", lambda **kw: ("good summary", 1)
        )
        engine.compress(_messages("one"), force=True)
        assert engine._dag.count_degraded_nodes() == 0
        doctor = json.loads(lcm_tools.lcm_doctor({}, engine=engine))
        check = next(c for c in doctor["checks"] if c["check"] == "degraded_summaries")
        assert check["status"] == "pass"
        # No degraded write -> no sidecar table: core schema shape is unchanged.
        tables = {
            row[0]
            for row in engine._dag.connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert SUMMARY_QUALITY_TABLE not in tables
    finally:
        engine.shutdown()


def test_degraded_node_repaired_once_on_later_successful_compaction(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    calls = []
    try:
        monkeypatch.setattr(
            lcm_engine, "summarize_with_escalation", lambda **kw: ("TRUNC_FALLBACK", 3)
        )
        first = engine.compress(_messages("one"), force=True)
        degraded = engine._dag.get_session_nodes("deg-session")[0]
        assert engine._dag.is_node_degraded(degraded.node_id)

        def good(**kwargs):
            calls.append(kwargs)
            return "REPAIRED or NEW summary\nExpand for details about: old", 1

        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", good)
        engine.compress(first + _messages("two"), force=True)

        repair_calls = [
            c for c in calls if c["source_provenance"].get("repair_of_node_id") == degraded.node_id
        ]
        assert len(repair_calls) == 1
        # Repair re-reads the original stored source messages, not the stub.
        assert "old one question" in repair_calls[0]["text"]
        repaired = engine._dag.get_node(degraded.node_id)
        assert repaired.summary.startswith("REPAIRED")
        assert repaired.source_ids == degraded.source_ids
        assert not engine._dag.is_node_degraded(degraded.node_id)
        assert engine._dag.count_degraded_nodes() == 0
        # FTS stays in sync with the replaced text.
        hits = engine._dag.search("REPAIRED", session_id="deg-session")
        assert any(hit.node_id == degraded.node_id for hit in hits)
        assert not engine._dag.search("TRUNC_FALLBACK", session_id="deg-session")
    finally:
        engine.shutdown()


def test_repair_is_bounded_to_one_node_per_compaction(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    try:
        monkeypatch.setattr(
            lcm_engine, "summarize_with_escalation", lambda **kw: ("TRUNC", 3)
        )
        ctx = engine.compress(_messages("one"), force=True)
        ctx = engine.compress(ctx + _messages("two"), force=True)
        assert engine._dag.count_degraded_nodes() >= 2
        before = engine._dag.count_degraded_nodes()

        monkeypatch.setattr(
            lcm_engine, "summarize_with_escalation", lambda **kw: ("good", 1)
        )
        assert engine._maybe_repair_degraded_summary() is True
        assert engine._dag.count_degraded_nodes() == before - 1
    finally:
        engine.shutdown()


def test_repair_respects_spend_guard(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    try:
        monkeypatch.setattr(
            lcm_engine, "summarize_with_escalation", lambda **kw: ("TRUNC", 3)
        )
        engine.compress(_messages("one"), force=True)
        monkeypatch.setattr(engine._summary_spend_guard, "allows", lambda **kw: False)

        def must_not_run(**kwargs):
            raise AssertionError("summarizer called while spend guard closed")

        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", must_not_run)
        assert engine._maybe_repair_degraded_summary() is False
        assert engine._dag.count_degraded_nodes() == 1
    finally:
        engine.shutdown()


def test_repair_gives_up_after_bounded_attempts(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    try:
        monkeypatch.setattr(
            lcm_engine, "summarize_with_escalation", lambda **kw: ("TRUNC", 3)
        )
        engine.compress(_messages("one"), force=True)
        for _ in range(3):
            assert engine._maybe_repair_degraded_summary() is False
        calls = []
        monkeypatch.setattr(
            lcm_engine,
            "summarize_with_escalation",
            lambda **kw: calls.append(kw) or ("good", 1),
        )
        assert engine._maybe_repair_degraded_summary() is False
        assert calls == []
        assert engine._dag.count_degraded_nodes() == 1
    finally:
        engine.shutdown()


def test_summary_quality_sidecar_keeps_interim_stamp_classification(tmp_path, monkeypatch):
    engine = _engine(tmp_path, degraded_summary_repair_enabled=False)
    try:
        monkeypatch.setattr(
            lcm_engine, "summarize_with_escalation", lambda **kw: ("TRUNC", 3)
        )
        engine.compress(_messages("one"), force=True)
        conn = engine._dag.connection
        conn.execute("UPDATE metadata SET value = '6' WHERE key = 'schema_version'")
        assert classify_version_mismatch(conn) == VERSION_MISMATCH_INTERIM_STAMP
        conn.execute("UPDATE metadata SET value = '5' WHERE key = 'schema_version'")
        conn.commit()
    finally:
        engine.shutdown()


def test_repair_of_degraded_condensed_node_caps_deep_verbatim(tmp_path, monkeypatch):
    """A degraded d1 node is repaired at depth=node.depth, so the deep verbatim
    cap applies through the real escalation path (only the LLM call is faked)."""
    import hermes_lcm.escalation as escalation
    from hermes_lcm.dag import SummaryNode
    from hermes_lcm.tokens import count_tokens

    engine = _engine(tmp_path)
    try:
        dag = engine._dag
        children = []
        for i in range(2):
            text = "## User requests verbatim\n" + "\n".join(
                f'- "child {i} ask {j} ' + "filler " * 30 + '"' for j in range(40)
            ) + "\n\n## Work completed\nNone."
            children.append(dag.add_node(SummaryNode(
                session_id="deg-session", depth=0, summary=text, token_count=count_tokens(text),
                source_ids=[], source_type="messages", created_at=float(i + 1),
            )))
        parent = dag.add_node(SummaryNode(
            session_id="deg-session", depth=1, summary="TRUNC", token_count=1,
            source_ids=children, source_type="nodes", created_at=3.0,
        ))
        dag.mark_node_degraded(parent, level=3)

        seen = {}

        def fake_llm(prompt, max_tokens, model="", timeout=None):
            seen["prompt"] = "\n".join(m["content"] for m in prompt)
            # an uncooperative model that copies every verbatim line through
            return "## User requests verbatim\n" + "\n".join(
                f'- "child 1 ask {j} ' + "filler " * 30 + '"' for j in range(40)
            ) + "\n\n## Work completed\n- merged\n\nExpand for details about: asks"

        monkeypatch.setattr(escalation, "_invoke_summary_llm", fake_llm)
        assert engine._maybe_repair_degraded_summary() is True

        repaired = next(n for n in dag.get_session_nodes("deg-session") if n.node_id == parent)
        assert not dag.is_node_degraded(parent)
        assert "Merge duplicates" in seen["prompt"]  # d1 rules, not the leaf rule
        section = repaired.summary.split("## User requests verbatim\n", 1)[1].split("\n## ", 1)[0]
        source_tokens = sum(n.token_count for n in dag.get_session_nodes("deg-session") if n.node_id in children)
        budget = max(1000, int(source_tokens * 0.40))
        assert count_tokens(section.strip()) <= escalation.deep_verbatim_cap(budget)
        assert "lcm_grep" in section
    finally:
        engine.shutdown()
