"""Dynamic verification of the Neon static review of 6cc50a3..2f98be6.

Each test encodes the CORRECT behaviour and therefore FAILS on 2f98be6 when
the reported bug is real. Only tmp_path SQLite files are used; no real
lcm.db is ever opened.

Finding map (task t_aa4cc90f -> Neon review numbering):
  1 -> Neon #1  replace_degraded_summary TOCTOU / nodes_fts corruption
  2 -> Neon #2  uncaught repair write error aborts compress()
  3 -> Neon #5  repair reads unhydrated raw_payload stubs
  4 -> Neon #6  repair runs after condensation and after an L3 pass
"""

import sqlite3


import hermes_lcm.engine as lcm_engine
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SUMMARY_QUALITY_TABLE, SummaryDAG, SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_tokens

SESSION = "verify-session"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _fts_integrity_errors(conn):
    """Return a list of FTS5 integrity-check failures for nodes_fts (empty = ok).

    ``rank=1`` makes FTS5 also compare the index against the external content
    table (summary_nodes), which is what a stale 'delete' or orphan row breaks.
    """
    errors = []
    for stmt in (
        "INSERT INTO nodes_fts(nodes_fts) VALUES('integrity-check')",
        "INSERT INTO nodes_fts(nodes_fts, rank) VALUES('integrity-check', 1)",
    ):
        try:
            conn.execute(stmt)
        except sqlite3.DatabaseError as exc:
            errors.append(f"{stmt} -> {type(exc).__name__}: {exc}")
    return errors


def _fts_rowids_matching(conn, term):
    return sorted(
        row[0]
        for row in conn.execute(
            "SELECT rowid FROM nodes_fts WHERE nodes_fts MATCH ?", (term,)
        )
    )


class _InterleavingConn:
    """Proxy for a sqlite3.Connection that runs a callback right before the
    first ``BEGIN IMMEDIATE`` -- i.e. exactly between replace_degraded_summary's
    pre-transaction SELECT and its write transaction."""

    def __init__(self, real, before_begin):
        self._real = real
        self._before_begin = before_begin
        self.fired = False

    def execute(self, sql, *args, **kwargs):
        if not self.fired and sql.strip().upper().startswith("BEGIN IMMEDIATE"):
            self.fired = True
            self._before_begin()
        return self._real.execute(sql, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _degraded_dag(tmp_path, text="TRUNCFALLBACK original stub words"):
    db = tmp_path / "toctou.db"
    dag_a = SummaryDAG(db)  # "this process": runs the repair
    node = SummaryNode(
        session_id=SESSION,
        depth=0,
        summary=text,
        token_count=count_tokens(text),
        source_ids=[1, 2],
        source_type="messages",
        created_at=1.0,
    )
    node_id = dag_a.add_node(node)
    dag_a.mark_node_degraded(node_id, level=3)
    dag_b = SummaryDAG(db)  # "another process" (gateway / CLI / subagent)
    return dag_a, dag_b, node_id


# ---------------------------------------------------------------------------
# Finding 1: replace_degraded_summary TOCTOU
# ---------------------------------------------------------------------------


def test_f1_concurrent_repair_between_read_and_write_keeps_nodes_fts_consistent(tmp_path):
    dag_a, dag_b, node_id = _degraded_dag(tmp_path)
    try:

        def concurrent_repair():
            assert dag_b.replace_degraded_summary(
                node_id,
                summary="REPAIREDBYB other process summary",
                token_count=5,
                expand_hint="",
                level=1,
            )

        proxy = _InterleavingConn(dag_a._conn, concurrent_repair)
        dag_a._conn = proxy
        result = dag_a.replace_degraded_summary(
            node_id,
            summary="REPAIREDBYA this process summary",
            token_count=5,
            expand_hint="",
            level=1,
        )
        assert proxy.fired
        dag_a._conn = proxy._real

        conn = dag_a._conn
        current = conn.execute(
            "SELECT summary FROM summary_nodes WHERE node_id = ?", (node_id,)
        ).fetchone()[0]
        errors = _fts_integrity_errors(conn)
        stale_hits = _fts_rowids_matching(conn, "REPAIREDBYB")
        # Correct behaviour: A sees the node is no longer degraded and backs
        # off (returns False), and the FTS index matches the content table.
        assert errors == [], (
            f"nodes_fts corrupted: {errors}; content now={current!r}; A result={result}; "
            f"MATCH 'REPAIREDBYB' (text no longer in content) still hits rowids {stale_hits}"
        )
        assert result is False, "replace ran on a node another process had already repaired"
        assert _fts_rowids_matching(conn, "REPAIREDBYB") == [node_id]
        assert _fts_rowids_matching(conn, "TRUNCFALLBACK") == []
    finally:
        dag_a.close()
        dag_b.close()


def test_f1_concurrent_delete_between_read_and_write_leaves_no_orphan_fts_row(tmp_path):
    dag_a, dag_b, node_id = _degraded_dag(tmp_path)
    try:

        def concurrent_delete():
            # e.g. session reset / delete_node_batch in another process; the
            # nodes_fts_delete trigger removes the FTS row with the real text.
            dag_b._conn.execute("DELETE FROM summary_nodes WHERE node_id = ?", (node_id,))
            dag_b._conn.commit()

        proxy = _InterleavingConn(dag_a._conn, concurrent_delete)
        dag_a._conn = proxy
        raised = None
        result = None
        try:
            result = dag_a.replace_degraded_summary(
                node_id,
                summary="REPAIREDBYA ghost summary",
                token_count=4,
                expand_hint="",
                level=1,
            )
        except sqlite3.DatabaseError as exc:
            raised = exc
        assert proxy.fired
        dag_a._conn = proxy._real
        # Correct behaviour: a clean "nothing to repair" (False), never an
        # exception escaping into compress().
        assert raised is None, (
            f"replace_degraded_summary raised {type(raised).__name__}: {raised} after a concurrent "
            "node delete (stale-text nodes_fts 'delete' on a vanished row)"
        )

        conn = dag_a._conn
        assert conn.execute(
            "SELECT COUNT(*) FROM summary_nodes WHERE node_id = ?", (node_id,)
        ).fetchone()[0] == 0
        orphan_hits = _fts_rowids_matching(conn, "REPAIREDBYA")
        errors = _fts_integrity_errors(conn)
        assert result is False, "replace reported success on a deleted node"
        assert orphan_hits == [], f"orphan nodes_fts row for deleted node: {orphan_hits}"
        assert errors == [], f"nodes_fts corrupted: {errors}"
    finally:
        dag_a.close()
        dag_b.close()


def test_f1_sequential_double_repair_is_rejected(tmp_path):
    """No concurrency needed: a second replace on an already-repaired node
    should be refused because degraded is no longer 1."""
    dag_a, dag_b, node_id = _degraded_dag(tmp_path)
    try:
        assert dag_a.replace_degraded_summary(
            node_id, summary="FIRSTFIX summary", token_count=2, expand_hint="", level=1
        )
        second = dag_a.replace_degraded_summary(
            node_id, summary="SECONDFIX summary", token_count=2, expand_hint="", level=2
        )
        assert second is False, "replace_degraded_summary does not re-check degraded=1"
        assert _fts_integrity_errors(dag_a._conn) == []
    finally:
        dag_a.close()
        dag_b.close()


# ---------------------------------------------------------------------------
# shared engine helpers for findings 2-4
# ---------------------------------------------------------------------------


def _engine(tmp_path, **overrides):
    config = LCMConfig(
        database_path=str(tmp_path / "verify.db"),
        fresh_tail_count=1,
        leaf_chunk_tokens=10,
        **overrides,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    engine.on_session_start(SESSION, platform="cli", context_length=200_000)
    return engine


def _messages(tag):
    return [
        {"role": "user", "content": f"old {tag} question " + "q" * 400},
        {"role": "assistant", "content": f"old {tag} answer " + "a" * 400},
        {"role": "user", "content": f"fresh {tag}"},
    ]


def _is_repair_call(kwargs):
    return "repair_of_node_id" in (kwargs.get("source_provenance") or {})


def _repair_attempts(engine, node_id):
    row = engine._dag.connection.execute(
        f"SELECT repair_attempts FROM {SUMMARY_QUALITY_TABLE} WHERE node_id = ?",
        (node_id,),
    ).fetchone()
    return None if row is None else int(row[0])


# ---------------------------------------------------------------------------
# Finding 2: uncaught repair write errors abort compress()
# ---------------------------------------------------------------------------


def test_f2_inner_purge_and_rollup_errors_are_already_contained(tmp_path, monkeypatch):
    """Control for Neon #2: _purge_embeddings_for_nodes and
    _invalidate_rollups_for_published_node -> mark_stale_for_published_summary
    swallow their own exceptions, so a real SQLite error raised INSIDE them
    does not escape. Only replace_degraded_summary is unguarded. Expected to
    PASS on 2f98be6."""
    import hermes_lcm.rollup_builder as rollup_builder
    import hermes_lcm.vector_store as vector_store

    import hermes_lcm.escalation as escalation

    # Background rollup maintenance (started at session bind) makes a real
    # summarizer call on its own thread; without a host it fails, opens the
    # shared circuit breaker, and the repair then correctly declines to run.
    # Stub the LLM chain so this control is deterministic.
    monkeypatch.setattr(escalation, "_invoke_summary_llm_chain", lambda *a, **kw: "Rollup summary.")
    engine = _engine(tmp_path, temporal_rollups_enabled=True)
    try:
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", lambda **kw: ("TRUNC_FALLBACK", 3))
        first = engine.compress(_messages("one"), force=True)
        degraded_id = engine._dag.get_session_nodes(SESSION)[0].node_id
        monkeypatch.setattr(
            lcm_engine, "summarize_with_escalation", lambda **kw: ("good summary\nExpand for details about: x", 1)
        )

        class ExplodingStore:
            def __init__(self, *a, **kw):
                raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(rollup_builder, "RollupStore", ExplodingStore)
        monkeypatch.setattr(vector_store, "VectorStore", ExplodingStore)
        # Force the purge branch without enabling the whole embedding pipeline.
        monkeypatch.setattr(
            engine,
            "_config",
            __import__("dataclasses").replace(engine._config, embeddings_enabled=True),
        )
        purge_calls = []
        original_purge = engine._purge_embeddings_for_nodes
        monkeypatch.setattr(
            engine,
            "_purge_embeddings_for_nodes",
            lambda ids, **kw: purge_calls.append(list(ids)) or original_purge(ids, **kw),
        )
        engine.compress(first + _messages("two"), force=True)
        assert [degraded_id] in purge_calls
        assert not engine._dag.is_node_degraded(degraded_id)
        assert engine._last_compression_status == "compacted"
    finally:
        engine.shutdown()


def test_f2_repair_write_error_does_not_abort_compress(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    try:
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", lambda **kw: ("TRUNC_FALLBACK", 3))
        first = engine.compress(_messages("one"), force=True)
        assert engine._dag.count_degraded_nodes(SESSION) == 1
        nodes_before = len(engine._dag.get_session_nodes(SESSION))

        monkeypatch.setattr(
            lcm_engine, "summarize_with_escalation", lambda **kw: ("good summary\nExpand for details about: x", 1)
        )
        armed = {"on": False}

        def flaky_replace(*a, **kw):
            armed["on"] = True
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(engine._dag, "replace_degraded_summary", flaky_replace)

        assembled = {"calls": 0}
        original_assemble = engine._assemble_context

        def spy_assemble(*a, **kw):
            assembled["calls"] += 1
            return original_assemble(*a, **kw)

        monkeypatch.setattr(engine, "_assemble_context", spy_assemble)

        raised = None
        try:
            engine.compress(first + _messages("two"), force=True)
        except sqlite3.OperationalError as exc:
            raised = exc

        nodes_after = len(engine._dag.get_session_nodes(SESSION))
        assert armed["on"], "repair path was not reached"
        assert nodes_after > nodes_before, "expected the new leaf node to be committed"
        assert raised is None, (
            f"compress() raised {raised!r} from the repair path after committing "
            f"{nodes_after - nodes_before} new node(s); _assemble_context calls={assembled['calls']}; "
            f"status={engine._last_compression_status!r}"
        )
        assert assembled["calls"] == 1
    finally:
        engine.shutdown()


def test_f2_real_sqlite_busy_during_repair_does_not_abort_compress(tmp_path, monkeypatch):
    """Same as above with a REAL lock: another connection holds the write lock
    while the repair's BEGIN IMMEDIATE runs, so SQLite returns SQLITE_BUSY."""
    engine = _engine(tmp_path)
    blocker = None
    try:
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", lambda **kw: ("TRUNC_FALLBACK", 3))
        first = engine.compress(_messages("one"), force=True)
        nodes_before = len(engine._dag.get_session_nodes(SESSION))
        engine._dag.connection.execute("PRAGMA busy_timeout = 100")

        def summarizer(**kwargs):
            nonlocal blocker
            if _is_repair_call(kwargs) and blocker is None:
                # Another process grabs the write lock while we are summarizing.
                blocker = sqlite3.connect(str(tmp_path / "verify.db"), isolation_level=None)
                blocker.execute("BEGIN IMMEDIATE")
            return "good summary\nExpand for details about: x", 1

        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summarizer)
        raised = None
        try:
            engine.compress(first + _messages("two"), force=True)
        except sqlite3.OperationalError as exc:
            raised = exc
        assert blocker is not None, "repair path was not reached"
        blocker.execute("ROLLBACK")
        nodes_after = len(engine._dag.get_session_nodes(SESSION))
        assert nodes_after > nodes_before
        assert raised is None, (
            f"compress() raised {raised!r} after committing {nodes_after - nodes_before} new node(s); "
            f"status={engine._last_compression_status!r}"
        )
    finally:
        if blocker is not None:
            blocker.close()
        engine.shutdown()


# ---------------------------------------------------------------------------
# Finding 3: repair reads unhydrated raw_payload stubs
# ---------------------------------------------------------------------------


def test_f3_repair_hydrates_externalized_raw_payload_sources(tmp_path, monkeypatch):
    engine = _engine(
        tmp_path,
        large_output_externalization_enabled=True,
        large_output_externalization_threshold_chars=200,
        large_output_externalization_path=str(tmp_path / "externalized"),
    )
    needle = "USER_REQUIREMENT_NEEDLE must keep the blue widget "
    long_user = needle + ("requirement detail " * 300)
    messages = [
        {"role": "user", "content": long_user},
        {"role": "assistant", "content": "ack " + "a" * 400},
        {"role": "user", "content": "fresh one"},
    ]
    calls = []
    try:
        def l3(**kwargs):
            calls.append(kwargs)
            return "TRUNC_FALLBACK", 3

        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", l3)
        engine.compress(messages, force=True)

        stored = engine._store.get_session_messages(SESSION)
        assert stored[0]["content"].startswith("[Externalized payload: kind=raw_payload;"), (
            "precondition: long user message is stored as a raw_payload stub"
        )
        degraded = [n for n in engine._dag.get_session_nodes(SESSION) if engine._dag.is_node_degraded(n.node_id)]
        assert degraded, "precondition: a degraded leaf exists"
        leaf_call = next(c for c in calls if not _is_repair_call(c))
        assert needle in leaf_call["text"], "leaf summarizer saw hydrated text (baseline)"

        # Inspect what the repair path would feed the summarizer.
        target = degraded[0]
        text, source_tokens = engine._degraded_summary_source_text(target)
        real_tokens = count_tokens(long_user)
        assert "[Externalized payload" not in text and needle in text and source_tokens >= real_tokens, (
            f"repair source is the stub, not the user's text (source_tokens={source_tokens}, "
            f"original user message alone={real_tokens} tokens, leaf pass saw "
            f"{leaf_call['source_tokens']}): {text[:240]!r}"
        )
    finally:
        engine.shutdown()


# ---------------------------------------------------------------------------
# Finding 4: repair runs after condensation and after an L3 pass
# ---------------------------------------------------------------------------


def test_f4_l3_compaction_does_not_burn_a_repair_attempt_in_same_call(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    calls = []
    try:
        def l3(**kwargs):
            calls.append(kwargs)
            return "TRUNC_FALLBACK", 3

        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", l3)
        engine.compress(_messages("one"), force=True)
        node = engine._dag.get_session_nodes(SESSION)[0]
        assert engine._dag.is_node_degraded(node.node_id)
        repair_calls = [c for c in calls if _is_repair_call(c)]
        attempts = _repair_attempts(engine, node.node_id)
        assert repair_calls == [] and attempts == 0, (
            f"the same compress() that produced the L3 node immediately retried it: "
            f"repair summarizer calls={len(repair_calls)}, repair_attempts={attempts}"
        )
    finally:
        engine.shutdown()


def test_f4_d1_condensation_does_not_absorb_degraded_d0_before_repair(tmp_path, monkeypatch):
    engine = _engine(tmp_path, condensation_fanin=2, incremental_max_depth=3)
    calls = []
    try:
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", lambda **kw: ("TRUNC_FALLBACK", 3))
        first = engine.compress(_messages("one"), force=True)
        d0 = engine._dag.get_session_nodes(SESSION)
        assert len(d0) == 1 and engine._dag.is_node_degraded(d0[0].node_id)
        degraded_id = d0[0].node_id

        def good(**kwargs):
            calls.append(kwargs)
            prov = kwargs.get("source_provenance") or {}
            if _is_repair_call(kwargs):
                return "REPAIRED_D0 summary\nExpand for details about: old", 1
            if prov.get("source_type") == "summary_nodes":
                return "D1_CONDENSED summary\nExpand for details about: both", 1
            return "GOOD_D0 summary\nExpand for details about: two", 1

        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", good)
        engine.compress(first + _messages("two"), force=True)

        order = [
            "repair" if _is_repair_call(c)
            else ("condense" if (c.get("source_provenance") or {}).get("source_type") == "summary_nodes" else "leaf")
            for c in calls
        ]
        nodes = engine._dag.get_session_nodes(SESSION)
        d1 = [n for n in nodes if n.depth == 1 and degraded_id in (n.source_ids or [])]
        condense_inputs = [
            c["text"] for c in calls
            if not _is_repair_call(c)
            and (c.get("source_provenance") or {}).get("source_type") == "summary_nodes"
        ]
        frontier_ids = {n.node_id for n in engine._dag.get_session_frontier(SESSION)}
        absorbed = bool(d1) and any("TRUNC_FALLBACK" in t for t in condense_inputs)
        assert not absorbed, (
            f"call order={order}; D1 {[n.node_id for n in d1]} was condensed from degraded D0 "
            f"{degraded_id} text; D0 repaired afterwards (degraded now={engine._dag.is_node_degraded(degraded_id)}, "
            f"session degraded count={engine._dag.count_degraded_nodes(SESSION)}); "
            f"D0 on frontier={degraded_id in frontier_ids}"
        )
    finally:
        engine.shutdown()


# ---------------------------------------------------------------------------
# Regressions for the fixes (fix/neon-2f98be6)
# ---------------------------------------------------------------------------


def test_f3_repair_skips_node_when_raw_payload_is_missing(tmp_path, monkeypatch):
    """A GC'd raw_payload must not be summarized as a stub; the node is skipped."""
    import shutil

    ext_dir = tmp_path / "externalized"
    engine = _engine(
        tmp_path,
        large_output_externalization_enabled=True,
        large_output_externalization_threshold_chars=200,
        large_output_externalization_path=str(ext_dir),
    )
    messages = [
        {"role": "user", "content": "needle " + ("requirement detail " * 300)},
        {"role": "assistant", "content": "ack " + "a" * 400},
        {"role": "user", "content": "fresh one"},
    ]
    try:
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", lambda **kw: ("TRUNC_FALLBACK", 3))
        engine.compress(messages, force=True)
        target = engine._dag.get_session_nodes(SESSION)[0]
        shutil.rmtree(ext_dir)
        assert engine._degraded_summary_source_text(target) == ("", 0)
        # Unrepairable: attempts are exhausted at once so it stops holding
        # condensation and is never retried.
        assert engine._maybe_repair_degraded_summary() is False
        assert _repair_attempts(engine, target.node_id) == 3
        assert engine._dag.next_degraded_node(SESSION) is None
    finally:
        engine.shutdown()


def test_f4_repair_runs_before_condensation_and_parent_gets_repaired_text(tmp_path, monkeypatch):
    engine = _engine(tmp_path, condensation_fanin=2, incremental_max_depth=3)
    calls = []
    try:
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", lambda **kw: ("TRUNC_FALLBACK", 3))
        first = engine.compress(_messages("one"), force=True)
        degraded_id = engine._dag.get_session_nodes(SESSION)[0].node_id

        def good(**kwargs):
            calls.append(kwargs)
            prov = kwargs.get("source_provenance") or {}
            if _is_repair_call(kwargs):
                return "REPAIRED_D0 summary\nExpand for details about: old", 1
            if prov.get("source_type") == "summary_nodes":
                return "D1_CONDENSED summary\nExpand for details about: both", 1
            return "GOOD_D0 summary\nExpand for details about: two", 1

        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", good)
        engine.compress(first + _messages("two"), force=True)
        order = [
            "repair" if _is_repair_call(c)
            else ("condense" if (c.get("source_provenance") or {}).get("source_type") == "summary_nodes" else "leaf")
            for c in calls
        ]
        assert order == ["leaf", "repair", "condense"], order
        condense_text = next(c["text"] for c in calls if order[calls.index(c)] == "condense")
        assert "REPAIRED_D0" in condense_text and "TRUNC_FALLBACK" not in condense_text
        assert not engine._dag.is_node_degraded(degraded_id)
    finally:
        engine.shutdown()


def test_f4_unrepairable_degraded_node_is_held_out_of_condensation(tmp_path, monkeypatch):
    """While a degraded D0 still has attempts left and the repair fails, the
    D1 condensation must not absorb it."""
    engine = _engine(tmp_path, condensation_fanin=2, incremental_max_depth=3)
    calls = []
    try:
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", lambda **kw: ("TRUNC_FALLBACK", 3))
        first = engine.compress(_messages("one"), force=True)
        degraded_id = engine._dag.get_session_nodes(SESSION)[0].node_id

        def repair_fails(**kwargs):
            calls.append(kwargs)
            if _is_repair_call(kwargs):
                return "STILL_TRUNC", 3
            return "GOOD summary\nExpand for details about: x", 1

        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", repair_fails)
        engine.compress(first + _messages("two"), force=True)
        assert _repair_attempts(engine, degraded_id) == 1
        assert not [n for n in engine._dag.get_session_nodes(SESSION) if degraded_id in (n.source_ids or []) and n.depth == 1]
        assert degraded_id in {n.node_id for n in engine._dag.get_session_frontier(SESSION)}
    finally:
        engine.shutdown()


def test_f2_cancellation_during_repair_write_still_propagates(tmp_path, monkeypatch):
    """The try/except around the repair write must not swallow cancellation."""

    class AuxiliaryExplicitCancellation(Exception):
        pass

    engine = _engine(tmp_path)
    try:
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", lambda **kw: ("TRUNC_FALLBACK", 3))
        engine.compress(_messages("one"), force=True)
        monkeypatch.setattr(
            lcm_engine, "summarize_with_escalation", lambda **kw: ("good summary\nExpand for details about: x", 1)
        )

        def cancel(*a, **kw):
            raise AuxiliaryExplicitCancellation()

        monkeypatch.setattr(engine._dag, "replace_degraded_summary", cancel)
        try:
            engine._maybe_repair_degraded_summary()
        except AuxiliaryExplicitCancellation:
            pass
        else:
            raise AssertionError("cancellation was swallowed by the repair write guard")
    finally:
        engine.shutdown()


def test_f2_repair_bookkeeping_lock_error_does_not_abort_compress(tmp_path, monkeypatch):
    """Neon re-review: record_repair_attempt itself can hit SQLITE_BUSY."""
    engine = _engine(tmp_path)
    try:
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", lambda **kw: ("TRUNC_FALLBACK", 3))
        first = engine.compress(_messages("one"), force=True)

        def summarizer(**kwargs):
            if _is_repair_call(kwargs):
                return "STILL_TRUNC", 3
            return "good summary\nExpand for details about: x", 1

        def locked(*a, **kw):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summarizer)
        monkeypatch.setattr(engine._dag, "record_repair_attempt", locked)
        engine.compress(first + _messages("two"), force=True)
        assert engine._last_compression_status == "compacted"
    finally:
        engine.shutdown()


def test_f4_degraded_hold_is_bounded_during_summarizer_outage(tmp_path, monkeypatch):
    """While every pass is L3 no repair runs; condensation must resume once two
    full groups wait behind the degraded node."""
    engine = _engine(tmp_path, condensation_fanin=2, incremental_max_depth=3)
    try:
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", lambda **kw: ("TRUNC_FALLBACK", 3))
        history = _messages("t0")
        for i in range(1, 6):
            history = engine.compress(history, force=True) + _messages(f"t{i}")
            if any(n.depth == 1 for n in engine._dag.get_session_nodes(SESSION)):
                break
        depth0_frontier = [n for n in engine._dag.get_session_frontier(SESSION) if n.depth == 0]
        assert any(n.depth == 1 for n in engine._dag.get_session_nodes(SESSION)), (
            f"no condensation after outage; depth-0 frontier={len(depth0_frontier)}"
        )
        assert len(depth0_frontier) < 4
    finally:
        engine.shutdown()


def test_next_degraded_node_prefers_frontier_nodes(tmp_path):
    db = tmp_path / "order.db"
    dag = SummaryDAG(db)
    try:
        def leaf(text):
            node = SummaryNode(session_id=SESSION, depth=0, summary=text, token_count=2,
                               source_ids=[], source_type="messages", created_at=1.0)
            dag.add_node(node)
            dag.mark_node_degraded(node.node_id, level=3)
            return node.node_id

        absorbed = leaf("old degraded")
        sibling = leaf("sibling")
        frontier = leaf("frontier degraded")
        dag.add_node(SummaryNode(session_id=SESSION, depth=1, summary="parent", token_count=1,
                                 source_ids=[absorbed, sibling], source_type="nodes", created_at=2.0))
        assert dag.next_degraded_node(SESSION).node_id == frontier
    finally:
        dag.close()


def test_f4_hold_survives_cache_friendly_gate_opening(tmp_path):
    """With cache-friendly condensation (min_debt_groups=2), the hold must
    still protect a degraded node when the backlog reaches the gate."""
    engine = _engine(
        tmp_path,
        condensation_fanin=2,
        cache_friendly_condensation_enabled=True,
        cache_friendly_min_debt_groups=2,
    )
    try:
        dag = engine._dag
        ids = []
        for i in range(4):
            node = SummaryNode(session_id=SESSION, depth=0, summary=f"leaf {i}", token_count=2,
                               source_ids=[], source_type="messages", created_at=float(i + 1))
            dag.add_node(node)
            ids.append(node.node_id)
        dag.mark_node_degraded(ids[1], level=3)
        nodes = dag.get_uncondensed_at_depth(SESSION, 0)
        held = engine._condensable_prefix_before_degraded(nodes, hold_limit=2 * 3)
        assert [n.node_id for n in held] == ids[:1]
    finally:
        engine.shutdown()


def test_threshold_sweep_prefers_healthy_group_over_releasing_degraded_hold(tmp_path):
    engine = _engine(tmp_path, condensation_fanin=2, incremental_max_depth=3)
    try:
        dag = engine._dag
        d0 = []
        for i in range(4):
            node = SummaryNode(session_id=SESSION, depth=0, summary=f"leaf {i}", token_count=2,
                               source_ids=[], source_type="messages", created_at=float(i + 1))
            dag.add_node(node)
            d0.append(node.node_id)
        dag.mark_node_degraded(d0[0], level=3)
        d1 = []
        for i in range(2):
            node = SummaryNode(session_id=SESSION, depth=1, summary=f"mid {i}", token_count=2,
                               source_ids=[], source_type="nodes", created_at=float(10 + i))
            dag.add_node(node)
            d1.append(node.node_id)
        group = engine._select_threshold_sweep_condensation_group()
        assert [n.node_id for n in group] == d1
    finally:
        engine.shutdown()
