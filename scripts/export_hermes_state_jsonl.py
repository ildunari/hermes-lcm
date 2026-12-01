#!/usr/bin/env python3
"""Export Hermes ``state.db`` chat history as JSONL for ``import_lossless_claw.py``.

Hermes keeps every session transcript in its own ``state.db``. A profile that
switches to the LCM context engine starts with an empty ``lcm.db``, so history
from before the switch is invisible to ``lcm_grep``/``lcm_expand``. This
operator script bridges that gap without a new import path: it writes one JSONL
file per Hermes session in the OpenClaw session-export shape that
``scripts/import_lossless_claw.py --source-jsonl-dir`` already supports, and the
existing importer (dry-run by default, backup before apply, idempotent per
``--import-id``) does the actual write.

Safety:

* ``state.db`` is opened through a read-only SQLite URI (``mode=ro``) with
  ``PRAGMA query_only``; this script never writes to it.
* No model is called. Rows are copied verbatim (role, content, tool calls,
  tool results, timestamp); nothing is summarized.
* The output directory must be new or empty and is created ``0700``; files are
  ``0600`` because they contain private chat history.

What is exported per message row: ``user``/``assistant``/``tool`` rows, including
inactive and compacted ones (that is the history the compressor dropped from the
live prompt). Skipped: ``session_meta`` rows and the built-in compressor's own
summary rows (``_compressed_summary``), which are not raw history. Rows carry no
``parent_id`` so the importer keeps every row instead of pruning to one branch.
Each row id is ``hermes-state:<messages.id>``, which makes re-running the
export + import later an idempotent catch-up that only adds new rows.

Example::

    python scripts/export_hermes_state_jsonl.py \
        --state-db ~/.hermes/state.db --out-dir /private/dir/export
    python scripts/import_lossless_claw.py \
        --source-jsonl-dir /private/dir/export --target-db ~/.hermes/lcm.db \
        --namespace hermes-state --agent buffy --import-id hermes-state-buffy --json
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterable

EXPORTED_ROLES = ("user", "assistant", "tool")
ROW_ID_PREFIX = "hermes-state:"


def _connect_readonly(state_db: Path) -> sqlite3.Connection:
    if not state_db.is_file():
        raise FileNotFoundError(f"state DB not found: {state_db}")
    conn = sqlite3.connect(state_db.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    conn.execute("PRAGMA query_only=1")
    conn.row_factory = sqlite3.Row
    return conn


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _safe_file_stem(session_id: str) -> str:
    stem = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in session_id)
    return stem[:200] or "session"


def _tool_calls(raw: Any) -> list[dict[str, Any]] | None:
    if raw in (None, "", "[]"):
        return None
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return None
    if not isinstance(value, list):
        return None
    calls: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        raw_function = item.get("function")
        function: dict[str, Any] = raw_function if isinstance(raw_function, dict) else {}
        call_id = item.get("id") or item.get("call_id")
        name = function.get("name") or item.get("name")
        if not call_id or not name:
            continue
        arguments = function.get("arguments", item.get("arguments", {}))
        calls.append({
            "id": str(call_id),
            "type": "function",
            "function": {"name": str(name), "arguments": arguments if isinstance(arguments, str)
                         else json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))},
        })
    return calls or None


def _message_row(row: sqlite3.Row) -> dict[str, Any]:
    message: dict[str, Any] = {"role": row["role"], "content": row["content"] if row["content"] is not None else ""}
    calls = _tool_calls(row["tool_calls"]) if row["role"] == "assistant" else None
    if calls:
        message["tool_calls"] = calls
    if row["role"] == "tool":
        if row["tool_call_id"]:
            message["tool_call_id"] = row["tool_call_id"]
        if row["tool_name"]:
            message["tool_name"] = row["tool_name"]
    return {
        "type": "message",
        "id": f"{ROW_ID_PREFIX}{row['id']}",
        "timestamp": row["timestamp"],
        "message": message,
    }


def select_sessions(conn: sqlite3.Connection, sessions: Iterable[str] | None) -> list[str]:
    wanted = [s for s in (sessions or []) if s]
    if wanted:
        found = []
        for prefix in wanted:
            rows = conn.execute("SELECT DISTINCT session_id FROM messages WHERE session_id LIKE ? ESCAPE '\\'",
                                (prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%",)
                                ).fetchall()
            found.extend(r[0] for r in rows)
        return sorted(set(found))
    return [r[0] for r in conn.execute("SELECT DISTINCT session_id FROM messages ORDER BY session_id")]


def export_state(
    *,
    state_db: str | Path,
    out_dir: str | Path,
    sessions: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Write one JSONL file per session. Returns per-session and total counts."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(out, 0o700)
    conn = _connect_readonly(Path(state_db))
    try:
        cols = _columns(conn, "messages")
        summary_filter = ("AND (_compressed_summary IS NULL OR _compressed_summary = 0)"
                          if "_compressed_summary" in cols else "")
        placeholders = ",".join("?" for _ in EXPORTED_ROLES)
        report: dict[str, Any] = {"state_db": str(state_db), "out_dir": str(out), "sessions": {},
                                  "files": 0, "rows_exported": 0, "rows_in_state": 0,
                                  "skipped_compressor_summaries": 0, "skipped_other_roles": 0}
        for session_id in select_sessions(conn, sessions):
            total = conn.execute("SELECT COUNT(*) FROM messages WHERE session_id = ?", (session_id,)).fetchone()[0]
            summaries = 0
            if summary_filter:
                summaries = conn.execute(
                    "SELECT COUNT(*) FROM messages WHERE session_id = ? AND _compressed_summary IS NOT NULL "
                    "AND _compressed_summary != 0", (session_id,)).fetchone()[0]
            rows = conn.execute(
                f"SELECT id, role, content, tool_call_id, tool_calls, tool_name, timestamp FROM messages "
                f"WHERE session_id = ? AND role IN ({placeholders}) {summary_filter} ORDER BY id",
                (session_id, *EXPORTED_ROLES),
            )
            path = out / f"{_safe_file_stem(session_id)}.jsonl"
            n = 0
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"type": "session", "id": session_id}) + "\n")
                for row in rows:
                    handle.write(json.dumps(_message_row(row), ensure_ascii=False) + "\n")
                    n += 1
            report["sessions"][session_id] = {"rows_in_state": total, "rows_exported": n,
                                              "skipped_compressor_summaries": summaries}
            report["files"] += 1
            report["rows_exported"] += n
            report["rows_in_state"] += total
            report["skipped_compressor_summaries"] += summaries
            report["skipped_other_roles"] += total - n - summaries
        return report
    finally:
        conn.close()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state-db", required=True, help="Hermes state.db (opened read-only)")
    parser.add_argument("--out-dir", required=True, help="New or empty directory for the JSONL files (0700)")
    parser.add_argument("--session", action="append", default=[],
                        help="Export only sessions whose id starts with this prefix. May be repeated.")
    parser.add_argument("--json", action="store_true", help="Print the machine-readable report")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = export_state(state_db=args.state_db, out_dir=args.out_dir, sessions=args.session)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"exported {report['rows_exported']} of {report['rows_in_state']} state rows from "
              f"{report['files']} sessions to {report['out_dir']}")
        print(f"  skipped: {report['skipped_compressor_summaries']} compressor summaries, "
              f"{report['skipped_other_roles']} non-chat rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
