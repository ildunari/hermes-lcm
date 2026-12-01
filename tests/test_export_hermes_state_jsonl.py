"""Tests for scripts/export_hermes_state_jsonl.py (Hermes state.db -> importer JSONL)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_state_db(path: Path) -> None:
    """A minimal Hermes state.db: the columns the exporter reads, plus a few it must ignore."""
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT,
            tool_call_id TEXT,
            tool_calls TEXT,
            tool_name TEXT,
            timestamp REAL NOT NULL,
            active INTEGER DEFAULT 1,
            compacted INTEGER DEFAULT 0,
            _compressed_summary INTEGER
        );
        """
    )
    call = [{"id": "call_1", "call_id": "call_1", "type": "function",
             "function": {"name": "terminal", "arguments": "{\"command\":\"ls\"}"}}]
    rows = [
        # Bot Chat: old, compacted-away history plus the live tail
        ("local-botchat", "session_meta", "{}", None, None, None, 1.0, 1, 0, None),
        ("local-botchat", "user", "remember the canary PLUM-HARBOR-7", None, None, None, 10.0, 0, 1, None),
        ("local-botchat", "assistant", "", None, json.dumps(call), None, 11.0, 0, 1, None),
        ("local-botchat", "tool", "file-a\nfile-b", "call_1", None, "terminal", 12.0, 0, 1, None),
        ("local-botchat", "assistant", "Done: PLUM-HARBOR-7 noted.", None, None, None, 13.0, 0, 1, None),
        ("local-botchat", "user", "[CONTEXT COMPACTION] summary of earlier turns", None, None, None, 14.0, 1, 0, 1),
        ("local-botchat", "user", "what was the canary?", None, None, None, 15.0, 1, 0, None),
        ("local-botchat", "assistant", "PLUM-HARBOR-7", None, None, None, 16.0, 1, 0, None),
        # an unrelated cron session
        ("cron_abc", "user", "daily check", None, None, None, 20.0, 1, 0, None),
        ("cron_abc", "assistant", "all good", None, None, None, 21.0, 1, 0, None),
    ]
    conn.executemany(
        "INSERT INTO messages (session_id, role, content, tool_call_id, tool_calls, tool_name, timestamp,"
        " active, compacted, _compressed_summary) VALUES (?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    conn.close()


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_export_then_import_copies_raw_history_and_never_writes_state(tmp_path):
    exporter = _load("export_hermes_state_jsonl", "export_hermes_state_jsonl.py")
    importer = _load("import_lossless_claw", "import_lossless_claw.py")
    state = tmp_path / "state.db"
    _make_state_db(state)
    before = _digest(state)
    out = tmp_path / "export"

    report = exporter.export_state(state_db=state, out_dir=out)

    assert _digest(state) == before, "state.db must be opened read-only"
    assert oct(out.stat().st_mode & 0o777) == "0o700"
    assert all(oct(p.stat().st_mode & 0o777) == "0o600" for p in out.iterdir())
    bot = report["sessions"]["local-botchat"]
    assert bot == {"rows_in_state": 8, "rows_exported": 6, "skipped_compressor_summaries": 1}
    assert report["rows_exported"] == 8 and report["files"] == 2

    target = tmp_path / "lcm.db"
    kwargs = dict(files=sorted(out.glob("*.jsonl")), target_db=target, namespace="hermes-state",
                  agent="buffy", import_id="hermes-state-test")
    dry = importer.import_jsonl_sessions(**kwargs)
    assert not target.exists(), "dry run must not create the target"
    assert dry.invalid_rows == 0, dry.warnings
    assert dry.would_import == 8

    applied = importer.import_jsonl_sessions(**kwargs, apply=True)
    assert applied.imported == 8 and applied.invalid_rows == 0

    conn = sqlite3.connect(target)
    by_session = dict(conn.execute("SELECT session_id, COUNT(*) FROM messages GROUP BY session_id"))
    assert by_session == {"hermes-state:agent:buffy:local-botchat": 6, "hermes-state:agent:buffy:cron_abc": 2}
    # the compacted-away canary is searchable raw history again, with its tool call linkage intact
    hits = conn.execute("SELECT role FROM messages WHERE content LIKE '%PLUM-HARBOR-7%' ORDER BY store_id").fetchall()
    assert [h[0] for h in hits] == ["user", "assistant", "assistant"]
    tool = conn.execute("SELECT tool_call_id, tool_name FROM messages WHERE role = 'tool'").fetchone()
    assert tool == ("call_1", "terminal")
    calls = json.loads(conn.execute("SELECT tool_calls FROM messages WHERE tool_calls IS NOT NULL").fetchone()[0])
    assert calls[0]["id"] == "call_1" and calls[0]["function"]["name"] == "terminal"
    assert conn.execute("SELECT COUNT(*) FROM messages WHERE content LIKE '%CONTEXT COMPACTION%'").fetchone()[0] == 0
    conn.close()

    # a later catch-up export of the same state imports nothing twice
    exporter.export_state(state_db=state, out_dir=tmp_path / "e2")
    again = importer.import_jsonl_sessions(**{**kwargs, "files": sorted((tmp_path / "e2").glob("*.jsonl"))},
                                           apply=True)
    assert again.imported == 0 and again.skipped_existing == 8
    assert _digest(state) == before


def test_session_prefix_filter_and_non_empty_out_dir_refused(tmp_path):
    exporter = _load("export_hermes_state_jsonl", "export_hermes_state_jsonl.py")
    state = tmp_path / "state.db"
    _make_state_db(state)
    report = exporter.export_state(state_db=state, out_dir=tmp_path / "one", sessions=["local-bot"])
    assert list(report["sessions"]) == ["local-botchat"]
    with pytest.raises(FileExistsError):
        exporter.export_state(state_db=state, out_dir=tmp_path / "one")
    # LIKE wildcards in a prefix are literal
    assert exporter.export_state(state_db=state, out_dir=tmp_path / "two", sessions=["%"])["files"] == 0
