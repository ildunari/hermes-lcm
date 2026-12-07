"""Summary DAG — hierarchical compaction graph.

Each node is a summary of source material (raw messages or lower-depth
summaries). Nodes form a directed acyclic graph where edges point from
a summary to its sources.

Depth semantics:
  D0 — leaf summaries of raw messages (minutes timescale)
  D1 — condensation of D0 nodes (hours)
  D2 — condensation of D1 nodes (days)
  D3+ — further condensation (weeks/months)
"""

import json
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .db_bootstrap import (
    ExternalContentFtsSpec,
    add_column_if_missing,
    configure_connection,
    ensure_external_content_fts,
    mark_migration_step_complete,
    refuse_schema_version_too_new,
    run_versioned_migrations,
)

# Sidecar recording summary nodes produced by the deterministic L3 fallback.
# Created lazily on the first degraded write (named migration step), so a
# database that never degraded keeps the plain v5 core shape. A sidecar is used
# instead of a summary_nodes column because ``SELECT n.*, rank`` readers index
# the FTS rank at a fixed column position.
SUMMARY_QUALITY_TABLE = "lcm_summary_quality"
SUMMARY_QUALITY_MIGRATION_STEP = "summary_quality_v1"
# Bounded repair attempts per degraded node (see engine repair path).
DEGRADED_REPAIR_MAX_ATTEMPTS = 3

_DELETE_SESSION_SCOPE_TABLE = "temp_lcm_delete_session_scope"
_DELETE_SESSION_SCOPE_INSERT_CHUNK = 512
from .search_query import (
    AGE_DECAY_RATE,
    compute_search_candidate_cap,
    compute_directness_rank_bonus_upper_bound,
    compute_directness_score,
    compute_like_fallback_fetch_limit,
    compute_search_fetch_limit,
    contains_risky_fts_ascii,
    count_term_matches,
    escape_like,
    extract_quoted_phrases,
    extract_search_terms,
    normalize_search_sort,
    requires_like_fallback,
    sanitize_fts5_query,
    sanitize_like_query,
    should_apply_directness_rank_adjustment,
)
from .store import _normalize_source_value, _UNKNOWN_SOURCE, _legacy_blank_source_clause


logger = logging.getLogger(__name__)


def _build_search_order_by(sort: str | None, recency_expr: str) -> str:
    normalized = normalize_search_sort(sort)
    if normalized == "relevance":
        return f"rank ASC, {recency_expr} DESC"
    if normalized == "hybrid":
        return (
            f"(rank / (1 + (MAX(0.0, ((strftime('%s','now') - {recency_expr}) / 3600.0)) * {AGE_DECAY_RATE}))) ASC, "
            f"{recency_expr} DESC"
        )
    return f"{recency_expr} DESC"


def _fallback_result_sort_key(node: "SummaryNode", sort: str | None) -> tuple[float, float, float]:
    normalized = normalize_search_sort(sort)
    score = float(node.search_rank or 0.0) * -1.0
    recency = float(node.latest_at or node.created_at or 0.0)
    directness = float(node.search_directness or 0.0)

    if normalized == "relevance":
        return (-score, -directness, -recency)
    if normalized == "hybrid":
        age_hours = max(0.0, (time.time() - recency) / 3600.0)
        blended = score / (1 + (age_hours * AGE_DECAY_RATE))
        return (-blended, -directness, -recency)
    return (-recency, -score, -directness)


def _fts_result_sort_key(node: "SummaryNode", sort: str | None) -> tuple[float, float, float]:
    normalized = normalize_search_sort(sort)
    rank = node.search_rank
    rank_value = float(rank) if rank is not None else float("inf")
    recency = float(node.latest_at or node.created_at or 0.0)
    directness = float(node.search_directness or 0.0)

    if normalized == "relevance":
        return (rank_value, -directness, -recency)
    if normalized == "hybrid":
        age_hours = max(0.0, (time.time() - recency) / 3600.0)
        strength = (-rank_value) if rank is not None else float("-inf")
        blended_strength = strength / (1 + (age_hours * AGE_DECAY_RATE)) if rank is not None else float("-inf")
        return (-blended_strength, -directness, -recency)
    return (-recency, rank_value, 0.0)


def _fts_primary_value(node: "SummaryNode", sort: str | None) -> float:
    normalized = normalize_search_sort(sort)
    rank = node.search_rank
    rank_value = float(rank) if rank is not None else float("inf")
    if normalized == "hybrid":
        recency = float(node.latest_at or node.created_at or 0.0)
        age_hours = max(0.0, (time.time() - recency) / 3600.0)
        strength = (-rank_value) if rank is not None else float("-inf")
        blended_strength = strength / (1 + (age_hours * AGE_DECAY_RATE)) if rank is not None else float("-inf")
        return -blended_strength
    return rank_value


def build_nodes_fts_spec() -> ExternalContentFtsSpec:
    return ExternalContentFtsSpec(
        table_name="nodes_fts",
        content_table="summary_nodes",
        content_rowid="node_id",
        indexed_column="summary",
        trigger_sqls=(
            """
            CREATE TRIGGER IF NOT EXISTS nodes_fts_insert
                AFTER INSERT ON summary_nodes BEGIN
                INSERT INTO nodes_fts(rowid, summary)
                    VALUES (new.node_id, new.summary);
            END;
            """,
            """
            CREATE TRIGGER IF NOT EXISTS nodes_fts_delete
                AFTER DELETE ON summary_nodes BEGIN
                INSERT INTO nodes_fts(nodes_fts, rowid, summary)
                    VALUES('delete', old.node_id, old.summary);
            END;
            """,
        ),
    )


@dataclass
class SummaryNode:
    """A single node in the summary DAG."""
    node_id: int = 0
    session_id: str = ""
    depth: int = 0
    summary: str = ""
    token_count: int = 0
    source_token_count: int = 0  # total tokens of source material
    source_ids: List[int] = field(default_factory=list)  # store_ids or node_ids
    source_type: str = "messages"  # "messages" or "nodes"
    created_at: float = 0.0
    earliest_at: float | None = None
    latest_at: float | None = None
    expand_hint: str = ""  # "Expand for details about: ..."
    search_rank: float | None = None
    search_directness: float = 0.0


class SummaryDAG:
    """SQLite-backed DAG of summary nodes."""

    DELETE_SESSION_SCOPE_TABLE = _DELETE_SESSION_SCOPE_TABLE

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._conn: Optional[sqlite3.Connection] = None
        self._db_lock = threading.RLock()
        self._init_db()

    @property
    def connection(self) -> Optional[sqlite3.Connection]:
        """The live SQLite connection, or ``None`` once :meth:`close` has run.

        Exposed for read-oriented diagnostics and inspection -- FTS sync counts,
        integrity checks, latest-node lookups -- that need ad-hoc queries the DAG
        does not wrap in a purpose-built method. Callers must treat it as
        read-only and tolerate ``None``; writes still go through the DAG's own
        methods so the ``_db_lock`` contract stays in one place.
        """
        return self._conn

    def _init_db(self):
        self._conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        refuse_schema_version_too_new(self._conn)
        configure_connection(self._conn)
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS summary_nodes (
                node_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                depth INTEGER NOT NULL DEFAULT 0,
                summary TEXT NOT NULL,
                token_count INTEGER DEFAULT 0,
                source_token_count INTEGER DEFAULT 0,
                source_ids TEXT NOT NULL DEFAULT '[]',
                source_type TEXT NOT NULL DEFAULT 'messages',
                created_at REAL NOT NULL,
                earliest_at REAL,
                latest_at REAL,
                expand_hint TEXT DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_nodes_session_depth
                ON summary_nodes(session_id, depth, created_at);
            CREATE INDEX IF NOT EXISTS idx_nodes_session_node
                ON summary_nodes(session_id, node_id);
            CREATE INDEX IF NOT EXISTS idx_nodes_session_depth_node
                ON summary_nodes(session_id, depth, node_id);

            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT
            );
        """)
        ensure_external_content_fts(
            self._conn,
            build_nodes_fts_spec(),
        )
        run_versioned_migrations(self._conn)
        self._ensure_source_window_columns()
        self._conn.commit()

    def _ensure_source_window_columns(self) -> None:
        columns = {
            row[1] for row in self._conn.execute("PRAGMA table_info(summary_nodes)").fetchall()
        }
        add_column_if_missing(
            self._conn, columns, "earliest_at",
            "ALTER TABLE summary_nodes ADD COLUMN earliest_at REAL",
        )
        add_column_if_missing(
            self._conn, columns, "latest_at",
            "ALTER TABLE summary_nodes ADD COLUMN latest_at REAL",
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_nodes_session_latest ON summary_nodes(session_id, latest_at, created_at)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_nodes_session_node "
            "ON summary_nodes(session_id, node_id)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_nodes_session_depth_node "
            "ON summary_nodes(session_id, depth, node_id)"
        )

    # -- Write --------------------------------------------------------------

    def add_node(self, node: SummaryNode) -> int:
        """Insert a summary node and return its node_id."""
        with self._db_lock:
            cur = self._conn.execute(
                """INSERT INTO summary_nodes
                   (session_id, depth, summary, token_count, source_token_count,
                    source_ids, source_type, created_at, earliest_at, latest_at, expand_hint)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    node.session_id,
                    node.depth,
                    node.summary,
                    node.token_count,
                    node.source_token_count,
                    json.dumps(node.source_ids),
                    node.source_type,
                    node.created_at or time.time(),
                    node.earliest_at,
                    node.latest_at,
                    node.expand_hint,
                ),
            )
            self._conn.commit()
            node.node_id = cur.lastrowid
            return node.node_id

    def covered_message_store_ids(self, session_id: str, store_ids: List[int]) -> set[int]:
        """Return the subset of ``store_ids`` already covered by a message leaf.

        A raw row is covered once any ``source_type='messages'`` node of the
        session lists it. Used to recognise raw rows an interrupted sweep
        already published so a retry neither re-summarizes nor duplicates them.
        """
        wanted = sorted({int(sid) for sid in store_ids if sid is not None})
        covered: set[int] = set()
        if not wanted:
            return covered
        with self._db_lock:
            for start in range(0, len(wanted), 500):
                batch = wanted[start:start + 500]
                placeholders = ",".join("?" * len(batch))
                rows = self._conn.execute(
                    f"""SELECT DISTINCT refs.value FROM summary_nodes n,
                           json_each(n.source_ids) refs
                       WHERE n.session_id = ? AND n.source_type = 'messages'
                       AND refs.type = 'integer' AND refs.value IN ({placeholders})""",
                    (session_id, *batch),
                ).fetchall()
                covered.update(int(row[0]) for row in rows)
        return covered

    def covering_message_leaves(
        self, session_id: str, store_ids: List[int],
    ) -> List[tuple[int, int]]:
        """``(node_id, token_count)`` of message leaves listing any of ``store_ids``."""
        wanted = sorted({int(sid) for sid in store_ids if sid is not None})
        found: dict[int, int] = {}
        if not wanted:
            return []
        with self._db_lock:
            for start in range(0, len(wanted), 500):
                batch = wanted[start:start + 500]
                placeholders = ",".join("?" * len(batch))
                rows = self._conn.execute(
                    f"""SELECT DISTINCT n.node_id, n.token_count FROM summary_nodes n,
                           json_each(n.source_ids) refs
                       WHERE n.session_id = ? AND n.source_type = 'messages'
                       AND refs.type = 'integer' AND refs.value IN ({placeholders})""",
                    (session_id, *batch),
                ).fetchall()
                for row in rows:
                    found[int(row[0])] = int(row[1] or 0)
        return sorted(found.items())

    # -- Summary quality (degraded L3 fallback markers) ----------------------

    def _summary_quality_table_exists(self) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
            (SUMMARY_QUALITY_TABLE,),
        ).fetchone()
        return row is not None

    def _ensure_summary_quality_table(self) -> None:
        self._conn.execute(
            f"""CREATE TABLE IF NOT EXISTS {SUMMARY_QUALITY_TABLE} (
                node_id INTEGER PRIMARY KEY,
                summary_level INTEGER NOT NULL,
                degraded INTEGER NOT NULL DEFAULT 0,
                reason TEXT NOT NULL DEFAULT '',
                recorded_at REAL NOT NULL,
                repair_attempts INTEGER NOT NULL DEFAULT 0,
                repaired_at REAL
            )"""
        )
        self._conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{SUMMARY_QUALITY_TABLE}_degraded "
            f"ON {SUMMARY_QUALITY_TABLE}(degraded, node_id)"
        )
        mark_migration_step_complete(self._conn, SUMMARY_QUALITY_MIGRATION_STEP)

    def mark_node_degraded(
        self, node_id: int, *, level: int, reason: str = "l3_deterministic_truncation"
    ) -> None:
        """Persist that ``node_id`` holds a deterministic fallback, not a summary."""
        if not node_id or node_id <= 0:
            return
        with self._db_lock:
            self._ensure_summary_quality_table()
            self._conn.execute(
                f"""INSERT INTO {SUMMARY_QUALITY_TABLE}
                    (node_id, summary_level, degraded, reason, recorded_at)
                    VALUES (?, ?, 1, ?, ?)
                    ON CONFLICT(node_id) DO UPDATE SET
                        summary_level = excluded.summary_level,
                        degraded = 1,
                        reason = excluded.reason,
                        recorded_at = excluded.recorded_at""",
                (int(node_id), int(level), str(reason), time.time()),
            )
            self._conn.commit()

    def count_degraded_nodes(self, session_id: str | None = None) -> int:
        """Count live degraded nodes, optionally for one session."""
        with self._db_lock:
            if self._conn is None or not self._summary_quality_table_exists():
                return 0
            sql = (
                f"SELECT COUNT(*) FROM {SUMMARY_QUALITY_TABLE} q "
                "JOIN summary_nodes n ON n.node_id = q.node_id WHERE q.degraded = 1"
            )
            args: tuple[Any, ...] = ()
            if session_id is not None:
                sql += " AND n.session_id = ?"
                args = (session_id,)
            return int(self._conn.execute(sql, args).fetchone()[0])

    def is_node_degraded(self, node_id: int) -> bool:
        with self._db_lock:
            if not self._summary_quality_table_exists():
                return False
            row = self._conn.execute(
                f"SELECT degraded FROM {SUMMARY_QUALITY_TABLE} WHERE node_id = ?",
                (int(node_id),),
            ).fetchone()
            return bool(row and row[0])

    def next_degraded_node(
        self, session_id: str, *, max_attempts: int = DEGRADED_REPAIR_MAX_ATTEMPTS
    ) -> Optional[SummaryNode]:
        """Return the next live degraded node with repair attempts left.

        Frontier (not yet condensed) nodes come first: they are what the
        provider sees, and they hold back condensation until repaired.
        """
        with self._db_lock:
            if not self._summary_quality_table_exists():
                return None
            row = self._conn.execute(
                f"""SELECT n.* FROM {SUMMARY_QUALITY_TABLE} q
                    JOIN summary_nodes n ON n.node_id = q.node_id
                    WHERE q.degraded = 1 AND n.session_id = ?
                      AND q.repair_attempts < ?
                    ORDER BY EXISTS (
                        SELECT 1 FROM summary_nodes p, json_each(p.source_ids) refs
                        WHERE p.session_id = n.session_id AND p.depth > n.depth
                          AND p.source_type = 'nodes'
                          AND refs.type = 'integer' AND refs.value = n.node_id
                    ), n.depth, n.node_id LIMIT 1""",
                (session_id, int(max_attempts)),
            ).fetchone()
        return self._row_to_node(row) if row else None

    def exhaust_repair_attempts(
        self, node_id: int, *, max_attempts: int = DEGRADED_REPAIR_MAX_ATTEMPTS
    ) -> None:
        """Mark a degraded node as out of repair attempts (it has no usable source)."""
        with self._db_lock:
            if not self._summary_quality_table_exists():
                return
            self._conn.execute(
                f"UPDATE {SUMMARY_QUALITY_TABLE} SET repair_attempts = MAX(repair_attempts, ?) "
                "WHERE node_id = ?",
                (int(max_attempts), int(node_id)),
            )
            self._conn.commit()

    def record_repair_attempt(self, node_id: int) -> None:
        with self._db_lock:
            if not self._summary_quality_table_exists():
                return
            self._conn.execute(
                f"UPDATE {SUMMARY_QUALITY_TABLE} SET repair_attempts = repair_attempts + 1 "
                "WHERE node_id = ?",
                (int(node_id),),
            )
            self._conn.commit()

    def replace_degraded_summary(
        self,
        node_id: int,
        *,
        summary: str,
        token_count: int,
        expand_hint: str,
        level: int,
    ) -> bool:
        """Swap a degraded node's text for a real summary, keeping FTS in sync.

        Node identity, depth, lineage and time window are unchanged, so parents
        and source mappings stay valid.

        Another process may repair or delete the node between the caller's
        read and this write, so the row is re-read inside the write
        transaction. Returns False (and changes nothing) when the node is gone
        or no longer degraded.
        """
        with self._db_lock:
            if not self._summary_quality_table_exists():
                return False
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                # Re-read under the write lock: the FTS 'delete' below must be
                # fed the exact text currently indexed, or the external-content
                # index is corrupted.
                row = self._conn.execute(
                    f"""SELECT n.summary FROM summary_nodes n
                        JOIN {SUMMARY_QUALITY_TABLE} q ON q.node_id = n.node_id
                        WHERE n.node_id = ? AND q.degraded = 1""",
                    (int(node_id),),
                ).fetchone()
                if row is None:
                    self._conn.rollback()
                    return False
                old_summary = row[0]
                cur = self._conn.execute(
                    "UPDATE summary_nodes SET summary = ?, token_count = ?, expand_hint = ? "
                    "WHERE node_id = ?",
                    (summary, int(token_count), expand_hint, int(node_id)),
                )
                if cur.rowcount != 1:
                    self._conn.rollback()
                    return False
                # nodes_fts is external-content with insert/delete triggers only.
                self._conn.execute(
                    "INSERT INTO nodes_fts(nodes_fts, rowid, summary) VALUES('delete', ?, ?)",
                    (int(node_id), old_summary),
                )
                self._conn.execute(
                    "INSERT INTO nodes_fts(rowid, summary) VALUES (?, ?)",
                    (int(node_id), summary),
                )
                cur = self._conn.execute(
                    f"""UPDATE {SUMMARY_QUALITY_TABLE}
                        SET degraded = 0, summary_level = ?, repaired_at = ?
                        WHERE node_id = ? AND degraded = 1""",
                    (int(level), time.time(), int(node_id)),
                )
                if cur.rowcount != 1:
                    self._conn.rollback()
                    return False
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return True

    def repairable_degraded_node_ids(
        self, node_ids: Sequence[int], *, max_attempts: int = DEGRADED_REPAIR_MAX_ATTEMPTS
    ) -> set[int]:
        """Return the subset of ``node_ids`` that are degraded with repair attempts left."""
        ids = [int(node_id) for node_id in node_ids if node_id]
        if not ids:
            return set()
        with self._db_lock:
            if not self._summary_quality_table_exists():
                return set()
            placeholders = ",".join("?" for _ in ids)
            rows = self._conn.execute(
                f"SELECT node_id FROM {SUMMARY_QUALITY_TABLE} "
                f"WHERE degraded = 1 AND repair_attempts < ? AND node_id IN ({placeholders})",
                (int(max_attempts), *ids),
            ).fetchall()
        return {int(row[0]) for row in rows}

    def count_orphan_quality_rows(self) -> int:
        """Count summary-quality sidecar rows whose summary node no longer exists."""
        with self._db_lock:
            if self._conn is None or not self._summary_quality_table_exists():
                return 0
            return int(
                self._conn.execute(
                    f"SELECT COUNT(*) FROM {SUMMARY_QUALITY_TABLE} q WHERE NOT EXISTS "
                    "(SELECT 1 FROM summary_nodes n WHERE n.node_id = q.node_id)"
                ).fetchone()[0]
            )

    @staticmethod
    def stage_delete_session_scope(
        conn: sqlite3.Connection,
        session_ids: Sequence[str],
    ) -> int:
        """Stage an arbitrarily large caller-owned session scope in TEMP SQL."""
        normalized = tuple(sorted({str(value) for value in session_ids if value}))
        conn.execute(
            f"CREATE TEMP TABLE IF NOT EXISTS {_DELETE_SESSION_SCOPE_TABLE}("
            "session_id TEXT PRIMARY KEY) WITHOUT ROWID"
        )
        conn.execute(f"DELETE FROM {_DELETE_SESSION_SCOPE_TABLE}")
        for offset in range(0, len(normalized), _DELETE_SESSION_SCOPE_INSERT_CHUNK):
            conn.executemany(
                f"INSERT INTO {_DELETE_SESSION_SCOPE_TABLE}(session_id) VALUES(?)",
                ((value,) for value in normalized[offset:offset + _DELETE_SESSION_SCOPE_INSERT_CHUNK]),
            )
        return len(normalized)

    @staticmethod
    def delete_node_batch(
        conn: sqlite3.Connection,
        session_ids: Sequence[str],
        *,
        min_depth: int | None = None,
        batch_size: int = 256,
        staged_scope: bool = False,
    ) -> list[int]:
        """Delete and return one deterministic, SQL-bounded node-id batch.

        The caller owns transaction boundaries. Temporal invalidation remains
        trigger-owned; the returned exact ids are for external consumers such
        as the embedding purge and are never pre-enumerated corpus-wide.
        """
        limit = max(1, min(256, int(batch_size)))
        if not staged_scope and not SummaryDAG.stage_delete_session_scope(conn, session_ids):
            return []
        where = "1 = 1"
        args: list[object] = []
        order = "n.session_id, n.node_id"
        if min_depth is not None:
            where += " AND n.depth < ?"
            args.append(int(min_depth))
            order = "n.session_id, n.depth, n.node_id"
        rows = conn.execute(
            f"SELECT n.node_id FROM summary_nodes AS n "
            f"JOIN {_DELETE_SESSION_SCOPE_TABLE} AS scope "
            f"ON scope.session_id = n.session_id WHERE {where} "
            f"ORDER BY {order} LIMIT ?",
            (*args, limit),
        ).fetchall()
        node_ids = [int(row[0]) for row in rows]
        if node_ids:
            id_placeholders = ",".join("?" for _ in node_ids)
            conn.execute(
                f"DELETE FROM summary_nodes WHERE node_id IN ({id_placeholders})",
                node_ids,
            )
            # The summary-quality sidecar is created lazily and has no FK, so
            # drop its rows for these nodes in the caller's transaction.
            if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
                (SUMMARY_QUALITY_TABLE,),
            ).fetchone():
                conn.execute(
                    f"DELETE FROM {SUMMARY_QUALITY_TABLE} WHERE node_id IN ({id_placeholders})",
                    node_ids,
                )
        return node_ids

    def _delete_nodes_batched(
        self,
        session_id: str,
        *,
        min_depth: int | None,
        on_deleted_batch: Callable[[list[int]], None] | None,
    ) -> int:
        deleted = 0
        while True:
            with self._db_lock:
                try:
                    self._conn.execute("BEGIN IMMEDIATE")
                    node_ids = self.delete_node_batch(
                        self._conn,
                        (session_id,),
                        min_depth=min_depth,
                    )
                    self._conn.commit()
                except Exception:
                    self._conn.rollback()
                    raise
            if not node_ids:
                return deleted
            deleted += len(node_ids)
            if on_deleted_batch is not None:
                on_deleted_batch(node_ids)

    def delete_below_depth(
        self,
        session_id: str,
        min_depth: int,
        *,
        on_deleted_batch: Callable[[list[int]], None] | None = None,
    ) -> int:
        """Delete all nodes for a session with depth < min_depth.

        Returns the number of deleted nodes. Used during session reset
        to retain only high-level summaries across sessions.
        """
        return self._delete_nodes_batched(
            session_id,
            min_depth=min_depth,
            on_deleted_batch=on_deleted_batch,
        )

    def delete_session_nodes(
        self,
        session_id: str,
        *,
        on_deleted_batch: Callable[[list[int]], None] | None = None,
    ) -> int:
        """Delete all nodes for a session. Returns count deleted."""
        return self._delete_nodes_batched(
            session_id,
            min_depth=None,
            on_deleted_batch=on_deleted_batch,
        )

    def reassign_session_nodes(self, old_session_id: str, new_session_id: str) -> int:
        """Move all nodes from one session_id to another.

        Used for /new carry-over where retained summaries should become part of
        the fresh session while preserving node IDs and node-to-node links.
        """
        with self._db_lock:
            cur = self._conn.execute(
                "UPDATE summary_nodes SET session_id = ? WHERE session_id = ?",
                (new_session_id, old_session_id),
            )
            moved = cur.rowcount
            self._conn.commit()
        return moved

    # -- Read ---------------------------------------------------------------

    def get_node(self, node_id: int) -> Optional[SummaryNode]:
        row = self._conn.execute(
            "SELECT * FROM summary_nodes WHERE node_id = ?", (node_id,)
        ).fetchone()
        return self._row_to_node(row) if row else None

    def get_session_nodes(self, session_id: str,
                          depth: int | None = None,
                          limit: int = 1000) -> List[SummaryNode]:
        """Get nodes for a session, optionally filtered by depth."""
        with self._db_lock:
            if depth is not None:
                rows = self._conn.execute(
                    """SELECT * FROM summary_nodes
                       WHERE session_id = ? AND depth = ?
                       ORDER BY created_at LIMIT ?""",
                    (session_id, depth, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """SELECT * FROM summary_nodes
                       WHERE session_id = ?
                       ORDER BY depth, created_at LIMIT ?""",
                    (session_id, limit),
                ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def get_session_node_ids_below_depth(
        self, session_id: str, min_depth: int | None
    ) -> List[int]:
        """All node ids for a session that a reset would delete, UNBOUNDED.

        ``min_depth=None`` returns every node id (the retain=0 case); otherwise it
        returns ids with ``depth < min_depth``. Unlike :meth:`get_session_nodes`
        (which caps at ``limit=1000``), this returns the complete set so
        deletion-driven rollup staleness covers every removed node, not just the
        first 1000.
        """
        with self._db_lock:
            if min_depth is None:
                rows = self._conn.execute(
                    "SELECT node_id FROM summary_nodes WHERE session_id = ?",
                    (session_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT node_id FROM summary_nodes WHERE session_id = ? AND depth < ?",
                    (session_id, min_depth),
                ).fetchall()
        return [int(r[0]) for r in rows if r[0] is not None]

    def count_at_depth(self, session_id: str, depth: int) -> int:
        """Count nodes at a specific depth for a session."""
        with self._db_lock:
            row = self._conn.execute(
                """SELECT COUNT(*) FROM summary_nodes
                   WHERE session_id = ? AND depth = ?""",
                (session_id, depth),
            ).fetchone()
        return row[0] if row else 0

    def get_session_node_count(self, session_id: str) -> int:
        """Count summary nodes for a session without loading node rows."""
        row = self._conn.execute(
            "SELECT COUNT(*) FROM summary_nodes WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return int(row[0] if row else 0)

    def get_session_depth_stats(self, session_id: str) -> Dict[int, Dict[str, int]]:
        """Aggregate per-depth node/token stats for a session."""
        rows = self._conn.execute(
            """SELECT depth,
                      COUNT(*) AS count,
                      COALESCE(SUM(token_count), 0) AS tokens,
                      COALESCE(SUM(source_token_count), 0) AS source_tokens
               FROM summary_nodes
               WHERE session_id = ?
               GROUP BY depth
               ORDER BY depth""",
            (session_id,),
        ).fetchall()
        return {
            int(row[0]): {
                "count": int(row[1] or 0),
                "tokens": int(row[2] or 0),
                "source_tokens": int(row[3] or 0),
            }
            for row in rows
        }

    def get_session_depth_samples(
        self,
        session_id: str,
        *,
        per_depth_limit: int = 20,
        depths: List[int] | None = None,
    ) -> Dict[int, List[SummaryNode]]:
        """Return a bounded ordered sample of nodes per depth."""
        if per_depth_limit <= 0:
            return {}
        if depths is None:
            depth_rows = self._conn.execute(
                """SELECT DISTINCT depth FROM summary_nodes
                   WHERE session_id = ?
                   ORDER BY depth""",
                (session_id,),
            ).fetchall()
            depths = [int(row[0]) for row in depth_rows]

        samples: Dict[int, List[SummaryNode]] = {}
        for depth in depths:
            rows = self._conn.execute(
                """SELECT * FROM summary_nodes
                   WHERE session_id = ? AND depth = ?
                   ORDER BY created_at LIMIT ?""",
                (session_id, depth, per_depth_limit),
            ).fetchall()
            samples[int(depth)] = [self._row_to_node(row) for row in rows]
        return samples

    def get_session_frontier(self, session_id: str) -> List[SummaryNode]:
        """Enumerate the complete visible frontier, not a retrieval sample.

        Budgeting belongs to context assembly. A convenience LIMIT here can
        hide the newest summaries before the assembler even sees them.
        """
        with self._db_lock:
            rows = self._conn.execute(
                """SELECT n.* FROM summary_nodes n
                   WHERE n.session_id = ? AND NOT EXISTS (
                       SELECT 1 FROM summary_nodes p,
                       json_each(p.source_ids) refs
                       WHERE p.session_id = ? AND p.depth > n.depth
                       AND p.source_type = 'nodes' AND refs.type = 'integer'
                       AND refs.value = n.node_id
                   )
                   ORDER BY n.depth, n.created_at, n.node_id""",
                (session_id, session_id),
            ).fetchall()
        return [self._row_to_node(row) for row in rows]

    def get_uncondensed_at_depth(self, session_id: str, depth: int,
                                  limit: int = 100) -> List[SummaryNode]:
        """Get nodes at a depth that haven't been condensed yet.

        A node is 'uncondensed' if it's not referenced as a source by
        any higher-depth node.
        """
        with self._db_lock:
            rows = self._conn.execute(
                """SELECT n.* FROM summary_nodes n
                   WHERE n.session_id = ? AND n.depth = ?
                   AND NOT EXISTS (
                       SELECT 1 FROM summary_nodes p,
                       json_each(p.source_ids) refs
                       WHERE p.session_id = ? AND p.depth > ? AND p.source_type = 'nodes'
                       AND refs.type = 'integer' AND refs.value = n.node_id
                   )
                   ORDER BY n.created_at LIMIT ?""",
                (session_id, depth, session_id, depth, limit),
            ).fetchall()
        return [self._row_to_node(r) for r in rows]

    # -- Search -------------------------------------------------------------

    def search(self, query: str, session_id: str | None = None,
               limit: int = 20, sort: str | None = None,
               source: str | None = None) -> List[SummaryNode]:
        """FTS5 search across summary nodes.

        Retrieval contract:
        - ``session_id`` limits which sessions are eligible
        - ``session_id=None`` means all sessions; an empty string is treated as
          a literal session id
        - ``source`` filters summaries by descendant raw-message lineage, not by
          session-level source presence
        - mixed-source nodes may match more than one ``source`` filter
        """
        safe_query = sanitize_fts5_query(query)
        terms = extract_search_terms(safe_query)
        phrases = extract_quoted_phrases(safe_query)
        # LIKE is the fallback for text sanitization LOSES (CJK/emoji) and for a
        # query with no term left after it. A raw natural-language question is
        # NOT one of those: it sanitizes to a term form the index answers, so it
        # stays on the FTS path (F31 §3).
        if requires_like_fallback(query, safe_query):
            return self._search_like(query, session_id=session_id, limit=limit, sort=sort, source=source)

        order_by = _build_search_order_by(sort, "COALESCE(n.latest_at, n.created_at)")
        fetch_limit = compute_search_fetch_limit(limit, terms, phrases)
        candidate_cap = compute_search_candidate_cap(limit)
        apply_directness_adjustment = should_apply_directness_rank_adjustment(terms, phrases)
        max_rank_bonus = compute_directness_rank_bonus_upper_bound(terms, phrases) * 2e-7
        offset = 0
        scanned_rows = 0
        results: list[SummaryNode] = []
        source_match_cache: dict[int, bool] = {}
        while True:
            try:
                with self._db_lock:
                    if session_id is not None:
                        rows = self._conn.execute(
                            f"""SELECT n.*, rank as search_rank FROM nodes_fts fts
                               JOIN summary_nodes n ON n.node_id = fts.rowid
                               WHERE nodes_fts MATCH ? AND n.session_id = ?
                               ORDER BY {order_by} LIMIT ? OFFSET ?""",
                            (safe_query, session_id, fetch_limit, offset),
                        ).fetchall()
                    else:
                        rows = self._conn.execute(
                            f"""SELECT n.*, rank as search_rank FROM nodes_fts fts
                               JOIN summary_nodes n ON n.node_id = fts.rowid
                               WHERE nodes_fts MATCH ?
                               ORDER BY {order_by} LIMIT ? OFFSET ?""",
                            (safe_query, fetch_limit, offset),
                        ).fetchall()
                scanned_rows += len(rows)
            except sqlite3.Error as exc:
                logger.warning("FTS node search failed, falling back to LIKE: %s", exc)
                return self._search_like(query, session_id=session_id, limit=limit, sort=sort, source=source)

            raw_nodes = [self._row_to_node(r) for r in rows]
            for node in raw_nodes:
                if source and not self._node_matches_source(node.node_id, source, cache=source_match_cache):
                    continue
                node.search_directness = compute_directness_score(node.summary, terms, phrases)
                if apply_directness_adjustment and node.search_rank is not None:
                    rank_adjustment = max(float(node.search_directness), 0.0)
                    node.search_rank = float(node.search_rank) - (rank_adjustment * 2e-7)
                results.append(node)
            results.sort(key=lambda node: _fts_result_sort_key(node, sort))

            exhausted = len(rows) < fetch_limit or scanned_rows >= candidate_cap
            if source and not exhausted:
                offset += len(rows)
                remaining = candidate_cap - scanned_rows
                if remaining <= 0:
                    return results[:limit]
                fetch_limit = min(fetch_limit * 2, remaining)
                continue

            if exhausted or not apply_directness_adjustment or len(results) <= limit:
                return results[:limit]

            worst_visible_primary = _fts_primary_value(results[min(limit, len(results)) - 1], sort)
            last_fetched_primary = _fts_primary_value(raw_nodes[-1], sort)
            best_unseen_primary = last_fetched_primary - max_rank_bonus
            if best_unseen_primary > worst_visible_primary:
                return results[:limit]

            offset += len(rows)
            remaining = candidate_cap - scanned_rows
            if remaining <= 0:
                return results[:limit]
            fetch_limit = min(fetch_limit * 2, remaining)

    def _search_like(self, query: str, session_id: str | None = None,
                     limit: int = 20, sort: str | None = None,
                     source: str | None = None) -> List[SummaryNode]:
        # LIKE keeps every character the index cannot spell (emoji, punctuation)
        # because substring matching is the only way to find those rows.
        safe_query = sanitize_like_query(query)
        terms = extract_search_terms(safe_query)
        phrases = extract_quoted_phrases(safe_query)
        if not terms:
            return []
        fetch_limit = compute_search_fetch_limit(limit, terms, phrases)

        where: list[str] = ["summary IS NOT NULL"]
        args: list[Any] = []
        if session_id is not None:
            where.append("session_id = ?")
            args.append(session_id)
        like_clauses = []
        for term in terms:
            like_clauses.append("summary LIKE ? ESCAPE '\\'")
            args.append(f"%{escape_like(term)}%")
        where.append("(" + " OR ".join(like_clauses) + ")")
        fetch_limit = compute_like_fallback_fetch_limit(limit, terms, phrases)
        base_args = list(args)
        collapse_risky_repeats = contains_risky_fts_ascii(query)
        candidate_cap = compute_search_candidate_cap(limit)
        offset = 0
        scanned_rows = 0
        nodes: list[SummaryNode] = []
        source_match_cache: dict[int, bool] = {}
        while True:
            with self._db_lock:
                rows = self._conn.execute(
                    f"""SELECT * FROM summary_nodes
                        WHERE {' AND '.join(where)}
                        LIMIT ? OFFSET ?""",
                    [*base_args, fetch_limit, offset],
                ).fetchall()
            scanned_rows += len(rows)
            for row in rows:
                node = self._row_to_node(row)
                if source and not self._node_matches_source(node.node_id, source, cache=source_match_cache):
                    continue
                score = sum(
                    min(count_term_matches(node.summary, term), 1) if collapse_risky_repeats else count_term_matches(node.summary, term)
                    for term in terms
                )
                if score <= 0:
                    continue
                node.search_rank = -float(score)
                node.search_directness = compute_directness_score(node.summary, terms, phrases)
                nodes.append(node)

            nodes.sort(key=lambda node: _fallback_result_sort_key(node, sort))
            if not source or len(rows) < fetch_limit or scanned_rows >= candidate_cap:
                return nodes[:limit]

            offset += len(rows)
            remaining = candidate_cap - scanned_rows
            if remaining <= 0:
                return nodes[:limit]
            fetch_limit = min(fetch_limit * 2, remaining)

    # -- DAG traversal ------------------------------------------------------

    def get_source_nodes(self, node: SummaryNode) -> List[SummaryNode]:
        """Get the immediate child nodes of a summary node."""
        if node.source_type != "nodes" or not node.source_ids:
            return []
        placeholders = ",".join("?" * len(node.source_ids))
        rows = self._conn.execute(
            f"""SELECT * FROM summary_nodes
                WHERE node_id IN ({placeholders})
                ORDER BY created_at""",
            node.source_ids,
        ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def source_message_ids(self, node_id: int, *, limit: int) -> List[int]:
        """Resolve a node to the store_ids of the messages underneath it.

        Walks ``source_ids`` down through nested nodes to the ``messages`` leaves,
        so a derived (depth > 0) node resolves to real rows rather than to the
        child nodes it was built from. Ordered by store_id and bounded by
        ``limit`` so a node summarizing a long session cannot flood a caller.

        A node's own summary text is generated prose and is never a citation for
        these rows; this is the lineage link, used to let the source MESSAGES be
        retrieved and cited in their own right.
        """
        if limit <= 0:
            return []
        with self._db_lock:
            rows = self._conn.execute(
                """
                WITH RECURSIVE source_walk(source_type, source_id) AS (
                    SELECT n.source_type, CAST(j.value AS INTEGER)
                    FROM summary_nodes n, json_each(n.source_ids) j
                    WHERE n.node_id = ?

                    UNION

                    SELECT child.source_type, CAST(j.value AS INTEGER)
                    FROM summary_nodes child
                    JOIN source_walk walk
                      ON walk.source_type = 'nodes'
                     AND child.node_id = walk.source_id
                    JOIN json_each(child.source_ids) j
                )
                SELECT DISTINCT m.store_id
                FROM source_walk walk
                JOIN messages m
                  ON walk.source_type = 'messages'
                 AND m.store_id = walk.source_id
                ORDER BY m.store_id
                LIMIT ?
                """,
                (node_id, limit),
            ).fetchall()
        return [int(row[0]) for row in rows]

    def _node_matches_source(
        self,
        node_id: int,
        source: str,
        *,
        cache: dict[int, bool] | None = None,
    ) -> bool:
        if not source:
            return True
        normalized_source = _normalize_source_value(source)
        if cache is not None and node_id in cache:
            return cache[node_id]
        legacy_blank_clause = _legacy_blank_source_clause("m.source")
        row = self._conn.execute(
            f"""
            WITH RECURSIVE source_walk(source_type, source_id) AS (
                SELECT n.source_type, CAST(j.value AS INTEGER)
                FROM summary_nodes n, json_each(n.source_ids) j
                WHERE n.node_id = ?

                UNION ALL

                SELECT child.source_type, CAST(j.value AS INTEGER)
                FROM summary_nodes child
                JOIN source_walk walk
                  ON walk.source_type = 'nodes'
                 AND child.node_id = walk.source_id
                JOIN json_each(child.source_ids) j
            )
            SELECT 1
            FROM source_walk walk
            JOIN messages m
              ON walk.source_type = 'messages'
             AND m.store_id = walk.source_id
            WHERE CASE
                    WHEN ? = ? THEN (m.source = ? OR {legacy_blank_clause})
                    ELSE m.source = ?
                  END
            LIMIT 1
            """,
            (node_id, normalized_source, _UNKNOWN_SOURCE, normalized_source, normalized_source),
        ).fetchone()
        matched = row is not None
        if cache is not None:
            cache[node_id] = matched
        return matched

    def get_source_time_window(self, node_ids: List[int]) -> tuple[float | None, float | None]:
        if not node_ids:
            return None, None
        placeholders = ",".join("?" * len(node_ids))
        with self._db_lock:
            row = self._conn.execute(
                f"""SELECT
                        MIN(COALESCE(earliest_at, created_at)),
                        MAX(COALESCE(latest_at, created_at))
                    FROM summary_nodes
                    WHERE node_id IN ({placeholders})""",
                node_ids,
            ).fetchone()
        if not row:
            return None, None
        return row[0], row[1]

    def describe_subtree(self, node_id: int) -> Dict[str, Any]:
        """Return metadata about a node's subtree without loading content."""
        node = self.get_node(node_id)
        if not node:
            return {"error": f"Node {node_id} not found"}

        children = []
        if node.source_type == "nodes":
            for child_node in self.get_source_nodes(node):
                children.append({
                    "node_id": child_node.node_id,
                    "depth": child_node.depth,
                    "token_count": child_node.token_count,
                    "source_token_count": child_node.source_token_count,
                    "expand_hint": child_node.expand_hint,
                })

        return {
            "node_id": node.node_id,
            "depth": node.depth,
            "token_count": node.token_count,
            "source_token_count": node.source_token_count,
            "source_type": node.source_type,
            "num_sources": len(node.source_ids),
            "earliest_at": node.earliest_at,
            "latest_at": node.latest_at,
            "expand_hint": node.expand_hint,
            "children": children,
        }

    # -- Helpers ------------------------------------------------------------

    def _row_to_node(self, row) -> SummaryNode:
        return SummaryNode(
            node_id=row[0],
            session_id=row[1],
            depth=row[2],
            summary=row[3],
            token_count=row[4],
            source_token_count=row[5],
            source_ids=json.loads(row[6]) if row[6] else [],
            source_type=row[7],
            created_at=row[8],
            earliest_at=row[9],
            latest_at=row[10],
            expand_hint=row[11] or "",
            search_rank=row[12] if len(row) > 12 else None,
        )

    def close(self) -> None:
        conn = getattr(self, "_conn", None)
        if conn:
            try:
                conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
            except sqlite3.Error:
                pass
            conn.close()
            self._conn = None

    def __del__(self) -> None:  # pragma: no cover - defensive resource cleanup
        try:
            self.close()
        except Exception:
            pass
