"""Regressions for the Neon/Sol review of the threshold full sweep (37be3d6)."""

from __future__ import annotations

import pytest

from .test_threshold_sweep_budget import (
    _engine,
    _first_word_summary,
    _sweep_messages,
)


class _HostAbort(BaseException):
    """Stands in for /stop, a commit-fence refusal or a host cancellation."""


def _leaf_nodes(instance):
    return sorted(
        (n for n in instance._dag.get_session_nodes("test-session") if n.depth == 0),
        key=lambda n: n.node_id,
    )


# -- 1. mid-sweep abort must not corrupt the DAG on retry ------------------------------


def test_retry_after_mid_sweep_abort_does_not_duplicate_or_write_empty_leaves(tmp_path):
    instance = _engine(
        tmp_path, "abort_retry", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=40,
    )
    calls = {"n": 0}

    def run_request(request, deadline=None, stop_check=None):
        calls["n"] += 1
        if calls["n"] == 3:
            raise _HostAbort()
        return _first_word_summary(request)

    instance._run_leaf_summary_request = run_request
    messages = _sweep_messages(8)
    try:
        with pytest.raises(_HostAbort):
            instance.compress(messages, current_tokens=10_000)
        committed = _leaf_nodes(instance)
        assert [n.summary for n in committed] == ["summary of fact-0", "summary of fact-1"]
        frontier_after_abort = instance._last_compacted_store_id
        assert frontier_after_abort > 0

        # The host kept its raw messages (the commit fence refused the rewrite)
        # and retries the same list.
        instance.compress(messages, current_tokens=10_000)
        nodes = _leaf_nodes(instance)
        assert all(n.source_ids for n in nodes), [n.source_ids for n in nodes]
        covered = [sid for n in nodes for sid in n.source_ids]
        assert len(covered) == len(set(covered)), "a raw row is covered by two leaves"
        summaries = [n.summary for n in nodes]
        assert summaries.count("summary of fact-0") == 1
        assert summaries.count("summary of fact-1") == 1
        assert instance._last_compacted_store_id >= frontier_after_abort
    finally:
        instance.shutdown()


def test_leaf_frontier_never_moves_backwards(tmp_path, monkeypatch):
    instance = _engine(
        tmp_path, "frontier_monotonic", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=40,
    )
    instance._run_leaf_summary_request = (
        lambda request, deadline=None, stop_check=None: _first_word_summary(request)
    )
    try:
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        frontier = instance._last_compacted_store_id
        assert frontier > 0
        seen = []
        real_persist = instance._persist_frontier_marker

        def recording_persist():
            seen.append(instance._last_compacted_store_id)
            real_persist()

        monkeypatch.setattr(instance, "_persist_frontier_marker", recording_persist)
        # Replaying the same already-compacted list must never rewind the frontier.
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        assert all(value >= frontier for value in seen)
        assert instance._last_compacted_store_id >= frontier
    finally:
        instance.shutdown()


def test_retry_recognises_leaf_whose_frontier_write_was_lost(tmp_path):
    """Sol: the node insert commits before the frontier write; a crash between them."""
    instance = _engine(
        tmp_path, "lost_frontier", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=40,
    )
    calls = {"n": 0}

    def run_request(request, deadline=None, stop_check=None):
        calls["n"] += 1
        if calls["n"] == 3:
            raise _HostAbort()
        return _first_word_summary(request)

    instance._run_leaf_summary_request = run_request
    messages = _sweep_messages(8)
    try:
        with pytest.raises(_HostAbort):
            instance.compress(messages, current_tokens=10_000)
        # Simulate losing the frontier write of the second committed leaf.
        first_leaf = _leaf_nodes(instance)[0]
        instance._last_compacted_store_id = max(first_leaf.source_ids)
        instance.compress(messages, current_tokens=10_000)
        nodes = _leaf_nodes(instance)
        covered = [sid for n in nodes for sid in n.source_ids]
        assert all(n.source_ids for n in nodes)
        assert len(covered) == len(set(covered))
        assert [n.summary for n in nodes].count("summary of fact-1") == 1
    finally:
        instance.shutdown()

