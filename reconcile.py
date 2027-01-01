"""Ingest-cursor reconciliation and replay-identity for the LCM engine (WS5 Seam 4).

The ``ReconcileMixin`` holds the machinery that reconciles the persisted store
tail against the active message list after a process restart, plus the stable
replay-identity primitives it relies on. These methods were lifted verbatim out
of ``LCMEngine`` and continue to run bound to the engine instance (``self`` is
the ``LCMEngine``), so they read the engine's runtime state (``_store``,
``_session_id``, ``_config``, ``_ingest_cursor`` is written by the engine from
the value these return) and call back into engine helpers through normal
attribute lookup. ``LCMEngine`` mixes this in, so no call site and no test
changes.

``_PRESERVED_OBJECTIVE_CONTEXT_PREFIX`` lives here (used by the reconciliation
scan) and is re-exported to ``engine.py``; the two tool-call-identity
staticmethods reference the mixin class directly rather than ``LCMEngine`` to
avoid an import cycle (staticmethod resolution is identical).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional

from .externalize import (
    extract_externalized_ref,
    externalized_tool_result_has_persisted_output_marker,
    find_externalized_tool_result_content_for_call,
    is_externalized_placeholder,
    load_externalized_payload,
    verified_externalized_replay_content,
    verified_replay_payload,
)
from .ingest_protection import (
    _add_inline_persisted_output_generation_metadata,
    _add_inline_persisted_output_identity_metadata,
    _expected_persisted_output_chars,
    _has_inline_persisted_output_generation_metadata,
    _has_lossy_sensitive_redaction,
    _is_hermes_persisted_output_marker,
    _json_has_duplicate_object_keys,
    _persisted_output_marker_identity_digest,
    _persisted_output_preview_prefix_digest,
    _persisted_output_saved_path,
    extract_all_externalized_payload_refs,
    extract_ingest_externalized_refs,
    recover_hermes_persisted_output_with_file_stat,
    redact_sensitive_value,
    restore_verified_replay_value,
)
from .message_content import normalize_content_value, text_content_for_pattern_matching
from .sanitize import _clean_active_assistant_message
from .store import _normalize_conversation_id_value, _normalize_observed_at

import logging

logger = logging.getLogger(__name__)

_PRESERVED_OBJECTIVE_CONTEXT_PREFIX = "[Current user objective preserved from compacted history]"
# Stored rows the ordered replay walk reads: at least the minimum, twice the
# replay length for a longer one (the store can hold rows the host omits), and
# never more than the maximum. A replay longer than the maximum is not walked.
_ORDERED_REPLAY_MIN_ROWS = 512
_ORDERED_REPLAY_MAX_ROWS = 8192
# Row comparisons one reconciliation may spend looking for store-only copies.
# Once spent, no further copy is stepped over and the rows are stored again.
_REPLAY_COPY_SCAN_BUDGET = 500_000
# Characters of opened externalized payloads one reconciliation may keep.
_REPLAY_PAYLOAD_CACHE_CHARS = 64 * 1024 * 1024
# Host context pruning (hermes-agent tools/results.py ARCHIVE_POINTER_SEP) ends a
# stub with " — full result: <display path>/cache/pruned/<name>".
_PRUNE_POINTER_RE = re.compile(r" \u2014 full result: (\S*/cache/pruned/([A-Za-z0-9_.-]+))")
_PRUNE_STUB_MAX_CHARS = 2_000
_PRUNE_ARCHIVE_MAX_BYTES = 4 * 1024 * 1024


class _ReplayKey(NamedTuple):
    role: str
    content: str
    call_id: str | None
    calls: str
    tool_name: str | None
    observed_at: float | None


class _CallOccurrence(NamedTuple):
    index: int
    request_stamp: float | None
    call_stamp: float | None

    def distinct_from(self, other: _CallOccurrence, separator: int) -> bool:
        return (other.index < separator < self.index
                or (self.call_stamp is not None and other.call_stamp is not None
                    and self.call_stamp != other.call_stamp)
                or (self.request_stamp is not None and other.request_stamp is not None
                    and self.request_stamp != other.request_stamp))


def _earlier_anchor_spans(anchors: list[int], cursor: int) -> list[tuple[int, int]]:
    """Return (anchor, rows to compare) for every anchor before the chosen one.

    The ordered walk aligns the replay on the *last* stored occurrence of its
    first tool call. An earlier occurrence must agree with that window, or the
    alignment is ambiguous. Agreement is checked only as far as the earlier
    copy reaches before the next occurrence begins: a copy an older build
    appended on an earlier resume is a literal prefix of today's window that
    stops where the next copy starts. Comparing a full ``cursor`` rows from it
    would run into the following copy and reject every later resume, which is
    what kept the duplicate rate at ~50% after fork PR #19. A genuinely
    different earlier turn still differs inside its own span and still rejects.
    """
    spans = []
    for index, anchor in enumerate(anchors[:-1]):
        spans.append((anchor, min(cursor, anchors[index + 1] - anchor)))
    return spans


def _same_occurrence_stamp(old: float | None, new: float | None) -> bool:
    """A host stamp on only one side is compatible; two different stamps are not."""
    return old is None or new is None or old == new


_HOST_IMAGE_PART_TYPES = frozenset({"image", "image_url", "input_image"})
_HOST_AUDIO_PART_TYPES = frozenset({"audio", "input_audio"})


def _host_durable_parts_text(content: Any) -> str | None:
    """Render a stored content-parts list the way the host saves it, or None.

    Mirrors hermes-agent ``session_rules.turns._durable_content``: text parts
    keep their text, an image becomes ``[screenshot]`` (with a caller-chosen
    detail), audio an omission marker, joined by newlines. Only a JSON list
    made entirely of those part types is rendered; anything else is None.
    """
    if not isinstance(content, str) or not content.startswith("["):
        return None
    try:
        parts = json.loads(content)
    except (TypeError, ValueError, RecursionError):
        return None
    if not isinstance(parts, list) or not parts:
        return None
    rendered = []
    saw_media = False
    for part in parts:
        if not isinstance(part, dict):
            return None
        kind = str(part.get("type"))
        if kind == "text":
            text = part.get("text", "")
            if not isinstance(text, str):
                return None
            rendered.append(text)
        elif kind in _HOST_IMAGE_PART_TYPES:
            url = part.get("image_url")
            detail = part.get("detail") or (url.get("detail") if isinstance(url, dict) else None)
            rendered.append(f"[screenshot detail={detail}]" if detail in ("low", "high", "auto") else "[screenshot]")
            saw_media = True
        elif kind in _HOST_AUDIO_PART_TYPES:
            rendered.append("[audio omitted: not kept in saved history]")
            saw_media = True
        else:
            return None
    # A text-only list is not a host projection difference worth crediting.
    return "\n".join(rendered) if saw_media else None


def host_message_identity(
    msg: Dict[str, Any], *, comparable: bool = True, redacted: Dict[str, Any] | None = None,
) -> tuple[str, str] | None:
    """``(message_uid, digest)`` of a host message, or None when it has no durable ID.

    Hermes gives each message one random ID and keeps it across restarts and
    compactions; a repeated message gets a new one. The host can also change a
    message under the same ID (an edit, a merge, a shortened tool result), so
    the digest of what was said is part of the identity. The digest is empty,
    and proves nothing about the content, when the caller says the stored text
    differs, or for a marker of output kept in a file, which can change while
    the marker does not. A request the host merged from several sends is named
    by all of their IDs, so sending one part again makes a new name.

    With ``redacted``, a message that redaction changes gets the digest of that
    view, starting with ``~``: two secrets can redact to the same text, so it
    can show an edit, never equality.
    """
    if not isinstance(msg, dict):
        return None
    absorbed = msg.get("_absorbed_message_uids") or []
    parts = [msg.get("message_uid"), *(absorbed if isinstance(absorbed, (list, tuple)) else [absorbed])]
    if not all(isinstance(part, str) and part and part.isascii() for part in parts):
        return None
    uid = "+".join(parts)
    content = msg.get("content")
    if not comparable or _is_hermes_persisted_output_marker(normalize_content_value(content) or ""):
        return uid, ""
    calls = msg.get("tool_calls")
    if redacted is not None and (redacted.get("content"), redacted.get("tool_calls")) == (content, calls):
        redacted = None
    if redacted is not None:
        content, calls = redacted.get("content"), redacted.get("tool_calls")
    try:
        if msg.get("role") == "assistant":
            # LCM strips reasoning from replies it keeps in context; that is no edit.
            cleaned = _clean_active_assistant_message({"role": "assistant", "content": content, "tool_calls": calls})
            if cleaned is not None:
                content, calls = cleaned.get("content"), cleaned.get("tool_calls")
        body = json.dumps(
            [msg.get("role"), "" if content is None else content, calls or None, msg.get("tool_call_id"),
             msg.get("tool_name") or None],
            sort_keys=True,
        )
    except (TypeError, ValueError, RecursionError):
        return uid, ""
    digest = hashlib.sha256(body.encode("utf-8", "surrogatepass")).hexdigest()
    return uid, digest if redacted is None else "~" + digest


def _same_replay_stamp(msg: dict, row: dict) -> bool:
    stored = row.get("observed_at") if row.get("observed_at_source") == "host_message_timestamp" else None
    # Gateway replay strips the timestamp key from assistant and tool rows.
    # Only the omitted field is neutral; payload and scope still have to match.
    if stored is not None and "timestamp" not in msg:
        role = msg.get("role")
        return role in ("assistant", "tool") and role == row.get("role")
    # Hermes can add a timestamp to an undated event on reload from state.db.
    incoming = _normalize_observed_at(msg.get("timestamp"))
    return incoming == stored or (
        stored is None and incoming is not None
        and msg.get("_db_persisted") is True and bool(msg.get("message_uid"))
        and incoming <= (row.get("ingested_at") or 0)
    )


class ReconcileMixin:
    _replay_scan_budget = _REPLAY_COPY_SCAN_BUDGET
    _replay_payload_cache: dict | None = None
    _replay_payload_cache_chars = 0

    def _open_replay_payload(self, marker: str, *, role: str, call_id: str | None) -> str | None:
        """Verified original of an externalized row, opened once per reconciliation."""
        cache = self._replay_payload_cache
        cache_key = (marker, role, call_id)
        if cache is not None and cache_key in cache:
            return cache[cache_key]
        content = verified_externalized_replay_content(
            marker, role=role, call_id=call_id,
            session_id=self._session_id, config=self._config, hermes_home=self._hermes_home,
        )
        if cache is not None:
            size = len(content or "")
            if self._replay_payload_cache_chars + size <= _REPLAY_PAYLOAD_CACHE_CHARS:
                self._replay_payload_cache_chars += size
                cache[cache_key] = content
        return content

    def _compatible_replay_window(self, earlier: list, chosen: list) -> bool:
        """True when an earlier stored copy agrees with the chosen window row for row.

        Role, call ids, tool calls and tool names must be identical, and so must
        the payload, either literally or after opening a verified externalized
        placeholder on either side (a live row can be externalized while its
        later replayed copy stored the same text inline). A host timestamp on
        one side only is compatible: the live row carries the host stamp and a
        later replayed copy of the same row does not. Two different host
        timestamps are distinct occurrences and never agree.
        """
        if len(earlier) != len(chosen):
            return False
        for old, new in zip(earlier, chosen):
            if old is None or new is None:
                return False  # an unkeyable row proves nothing; fail closed
            if (old.role, old.call_id, old.calls, old.tool_name) != (new.role, new.call_id, new.calls, new.tool_name):
                return False
            if not _same_occurrence_stamp(old.observed_at, new.observed_at):
                return False
            if old.role == "user" and old.observed_at != new.observed_at:
                # Hosts keep a user row's timestamp on replay, so a user row
                # stamped on one side only is a different occurrence.
                return False
            if old.content == new.content:
                continue
            if not (self._same_replay_payload(old, new) or self._same_replay_payload(new, old)):
                return False
        return True

    @staticmethod
    def _canonicalize_tool_call_identity_value(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: ReconcileMixin._canonicalize_tool_call_identity_value(val)
                for key, val in value.items()
            }
        if isinstance(value, list):
            return [ReconcileMixin._canonicalize_tool_call_identity_value(item) for item in value]
        if isinstance(value, str):
            stripped = value.strip()
            if stripped and stripped[0] in "[{":
                if _json_has_duplicate_object_keys(value):
                    return value
                try:
                    parsed = json.loads(value)
                except (TypeError, ValueError, json.JSONDecodeError):
                    return value
                if isinstance(parsed, (dict, list)):
                    canonical = ReconcileMixin._canonicalize_tool_call_identity_value(parsed)
                    return json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            return value
        return value

    @staticmethod
    def _stable_tool_calls_identity(tool_calls: Any) -> str:
        if not tool_calls:
            return ""
        try:
            canonical = ReconcileMixin._canonicalize_tool_call_identity_value(tool_calls)
            return json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        except (TypeError, ValueError):
            return str(tool_calls)

    def _has_durable_persisted_output_replay_identity(self, msg: Dict[str, Any]) -> bool:
        role = str(msg.get("role") or "unknown")
        content = normalize_content_value(msg.get("content")) or ""
        if role != "tool" or not _is_hermes_persisted_output_marker(content):
            return False
        expected_chars = _expected_persisted_output_chars(content)
        persisted_output_source_path = _persisted_output_saved_path(content)
        persisted_output_preview_sha256, allow_redacted_preview_match = self._persisted_output_marker_replay_proof(content)
        if (
            expected_chars is None
            or not persisted_output_source_path
            or not persisted_output_preview_sha256
        ):
            return False
        recovered_with_stat = recover_hermes_persisted_output_with_file_stat(content)
        if recovered_with_stat is None:
            return False
        require_live_file_freshness = True
        durable_content = find_externalized_tool_result_content_for_call(
            tool_call_id=str(msg.get("tool_call_id") or ""),
            session_id=str(msg.get("session_id") or self._session_id or ""),
            expected_chars=expected_chars,
            persisted_output_source_path=persisted_output_source_path,
            persisted_output_preview_sha256=persisted_output_preview_sha256,
            require_persisted_output_file_not_newer=require_live_file_freshness,
            allow_redacted_preview_match=allow_redacted_preview_match,
            config=self._config,
            hermes_home=self._hermes_home,
        )
        if durable_content is None:
            return False
        if recovered_with_stat is not None:
            recovered_content, _file_stat = recovered_with_stat
            if not self._recovered_content_matches_durable_identity(recovered_content, durable_content):
                return False
        return True

    def _message_replay_identity(
        self, msg: Dict[str, Any], *, stored_row: bool = False, open_quoted: bool = True,
    ) -> tuple[str, str, str, str]:
        """What a message says, for comparing. Without ``open_quoted``, a file reference inside other text stays text."""
        role = str(msg.get("role") or "unknown")
        content = normalize_content_value(msg.get("content")) or ""
        if (
            role == "tool"
            and _is_hermes_persisted_output_marker(content)
            and bool(getattr(self._config, "large_output_externalization_enabled", True))
        ):
            expected_chars = _expected_persisted_output_chars(content)
            persisted_output_source_path = _persisted_output_saved_path(content)
            persisted_output_preview_sha256, allow_redacted_preview_match = self._persisted_output_marker_replay_proof(content)
            durable_content = None
            recovered_with_stat = recover_hermes_persisted_output_with_file_stat(content) if not stored_row else None
            recovered_content = recovered_with_stat[0] if recovered_with_stat is not None else None
            recovered_identity_content = None
            if recovered_content is not None:
                recovered_identity_content = normalize_content_value(
                    redact_sensitive_value(
                        recovered_content,
                        self._config,
                        parse_json_strings=False,
                    )
                )
            require_live_file_freshness = recovered_with_stat is not None

            def live_file_generation_identity() -> str:
                try:
                    live_stat = Path(str(persisted_output_source_path)).stat()
                    return (
                        "[LCM persisted-output live file: "
                        f"path={persisted_output_source_path}; "
                        f"mtime_ns={live_stat.st_mtime_ns}; "
                        f"chars={expected_chars}]"
                    )
                except OSError:
                    return (
                        "[LCM persisted-output live file: "
                        f"path={persisted_output_source_path}; "
                        f"chars={expected_chars}]"
                    )

            if (
                not stored_row
                and expected_chars is not None
                and persisted_output_source_path
                and persisted_output_preview_sha256
                and recovered_with_stat is not None
            ):
                durable_content = find_externalized_tool_result_content_for_call(
                    tool_call_id=str(msg.get("tool_call_id") or ""),
                    session_id=str(msg.get("session_id") or self._session_id or ""),
                    expected_chars=expected_chars,
                    persisted_output_source_path=persisted_output_source_path,
                    persisted_output_preview_sha256=persisted_output_preview_sha256,
                    require_persisted_output_file_not_newer=require_live_file_freshness,
                    allow_redacted_preview_match=allow_redacted_preview_match,
                    config=self._config,
                    hermes_home=self._hermes_home,
                )
            if durable_content is not None and (
                recovered_content is None or self._recovered_content_matches_durable_identity(recovered_content, durable_content)
            ):
                content = durable_content
            elif recovered_content is not None:
                stale_durable_content = find_externalized_tool_result_content_for_call(
                    tool_call_id=str(msg.get("tool_call_id") or ""),
                    session_id=str(msg.get("session_id") or self._session_id or ""),
                    expected_chars=expected_chars,
                    persisted_output_source_path=persisted_output_source_path,
                    persisted_output_preview_sha256=persisted_output_preview_sha256,
                    allow_redacted_preview_match=allow_redacted_preview_match,
                    config=self._config,
                    hermes_home=self._hermes_home,
                )
                if (
                    stale_durable_content is not None
                    and self._recovered_content_matches_durable_identity(recovered_content, stale_durable_content)
                    and not _has_lossy_sensitive_redaction(stale_durable_content)
                    and not _has_lossy_sensitive_redaction(recovered_identity_content)
                ):
                    content = stale_durable_content
                elif stale_durable_content is not None:
                    content = live_file_generation_identity()
                elif recovered_with_stat is not None:
                    content = _add_inline_persisted_output_generation_metadata(
                        _add_inline_persisted_output_identity_metadata(
                            content,
                            _persisted_output_marker_identity_digest(content),
                        ),
                        recovered_with_stat[1],
                    )
                elif recovered_identity_content is not None:
                    content = recovered_identity_content
        tool_calls = msg.get("tool_calls")
        if stored_row:
            session_id = str(msg.get("session_id") or self._session_id or "")
            content = self._restore_ingest_payload_placeholders_in_content_identity(
                content,
                session_id=session_id,
            )
            tool_calls = self._restore_ingest_payload_placeholders_in_value(tool_calls, session_id=session_id)
        ref = extract_externalized_ref(content)
        # LCM shortens a live tool result to its marker inside the result's own list. Nothing else gets that form.
        stub = role == "tool" and not stored_row
        if ref and not open_quoted and self._says_more_than_its_reference(
                {"content": self._only_text_part(content) if stub else content}):
            ref = None
        if ref and "quarantined_assistant_output" not in content:
            payload = load_externalized_payload(
                ref,
                config=self._config,
                hermes_home=self._hermes_home,
            )
            if payload is not None and isinstance(payload.get("content"), str):
                content = payload["content"]
        tool_calls_identity = self._stable_tool_calls_identity(tool_calls)
        return (
            role,
            content,
            str(msg.get("tool_call_id") or ""),
            tool_calls_identity,
        )

    @staticmethod
    def _matches_store_tail_suffix(
        stored_tail: list[tuple[str, str, str, str]],
        candidate_prefix: list[tuple[str, str, str, str]],
    ) -> bool:
        if not candidate_prefix:
            return True
        if len(candidate_prefix) > len(stored_tail):
            return False
        return stored_tail[-len(candidate_prefix) :] == candidate_prefix

    @staticmethod
    def _strip_inline_persisted_output_generation_identity(
        identity: tuple[str, str, str, str],
    ) -> tuple[str, str, str, str]:
        role, content, tool_call_id, tool_calls = identity
        if role != "tool" or not isinstance(content, str):
            return identity
        stripped = re.sub(
            r"\n?\[LCM persisted-output file generation: "
            r"size=\d+; mtime_ns=\d+; ctime_ns=\d+\]\n?(?=</persisted-output>)",
            "\n",
            content,
        )
        return (role, stripped, tool_call_id, tool_calls)

    def _stored_row_has_durable_persisted_output_marker(self, row: Dict[str, Any]) -> bool:
        if str(row.get("role") or "") != "tool":
            return False
        content = normalize_content_value(row.get("content")) or ""
        ref = extract_externalized_ref(content)
        if not ref:
            return False
        return externalized_tool_result_has_persisted_output_marker(
            ref,
            config=self._config,
            hermes_home=self._hermes_home,
        )

    @staticmethod
    def _persisted_output_durable_wildcard_identity(
        identity: tuple[str, str, str, str],
    ) -> tuple[str, str, str, str]:
        role, _content, tool_call_id, tool_calls = identity
        return (role, "[LCM persisted-output durable replay]", tool_call_id, tool_calls)

    def _matches_persisted_output_durable_full_replay(
        self,
        candidate_messages: list[Dict[str, Any]],
        candidate_prefix: list[tuple[str, str, str, str]],
        stored_tail: list[tuple[str, str, str, str]],
        stored_tail_rows: list[Dict[str, Any]] | None,
    ) -> bool:
        if not stored_tail_rows or len(candidate_prefix) != len(stored_tail) or len(candidate_messages) != len(candidate_prefix):
            return False
        transformed_candidate: list[tuple[str, str, str, str]] = []
        transformed_stored: list[tuple[str, str, str, str]] = []
        saw_persisted_output = False
        for candidate_msg, candidate_identity, stored_identity, stored_row in zip(
            candidate_messages,
            candidate_prefix,
            stored_tail,
            stored_tail_rows,
        ):
            candidate_content = normalize_content_value(candidate_msg.get("content")) or ""
            candidate_is_persisted_marker = (
                str(candidate_msg.get("role") or "") == "tool"
                and _is_hermes_persisted_output_marker(candidate_content)
            )
            stored_is_persisted_output = self._stored_row_has_durable_persisted_output_marker(stored_row)
            if candidate_is_persisted_marker or stored_is_persisted_output:
                if (
                    not candidate_is_persisted_marker
                    or not stored_is_persisted_output
                    or not self._has_durable_persisted_output_replay_identity(candidate_msg)
                ):
                    return False
                saw_persisted_output = True
                transformed_candidate.append(self._persisted_output_durable_wildcard_identity(candidate_identity))
                transformed_stored.append(self._persisted_output_durable_wildcard_identity(stored_identity))
                continue
            transformed_candidate.append(candidate_identity)
            transformed_stored.append(stored_identity)
        return saw_persisted_output and transformed_candidate == transformed_stored

    @classmethod
    def _identity_content_for_active_cleanup(cls, content: str) -> Any:
        """Decode canonical stored JSON content before active-cleanup checks.

        Structured assistant content is persisted as deterministic JSON. Active
        replay cleanup sees the original list/dict shape, so restart
        reconciliation has to decode the stored identity before deciding whether
        a durable assistant row could be absent from sanitized active context.
        """
        if not isinstance(content, str):
            return content
        try:
            decoded = json.loads(content)
        except (TypeError, ValueError, json.JSONDecodeError):
            return content
        if isinstance(decoded, (list, dict)) and normalize_content_value(decoded) == content:
            return decoded
        return content

    @classmethod
    def _active_cleanup_replay_identity(
        cls,
        identity: tuple[str, str, str, str],
    ) -> tuple[str, str, str, str] | None:
        role, content, tool_call_id, tool_calls = identity
        if role != "assistant":
            return identity
        msg: dict[str, Any] = {
            "role": role,
            "content": cls._identity_content_for_active_cleanup(content),
        }
        if tool_calls:
            try:
                decoded_tool_calls = json.loads(tool_calls)
            except (TypeError, ValueError, json.JSONDecodeError):
                decoded_tool_calls = tool_calls
            msg["tool_calls"] = decoded_tool_calls
        cleaned = _clean_active_assistant_message(msg)
        if cleaned is None:
            return None
        return (
            role,
            normalize_content_value(cleaned.get("content")) or "",
            tool_call_id,
            tool_calls,
        )

    @staticmethod
    def _is_quarantined_assistant_replay_identity(identity: tuple[str, str, str, str]) -> bool:
        role, content, _tool_call_id, _tool_calls = identity
        if role != "assistant":
            return False
        text = str(content or "").strip()
        return bool(
            re.fullmatch(
                r"\[Externalized LCM ingest payload: assistant output quarantined; "
                r"kind=quarantined_assistant_output; "
                r"reason=[A-Za-z0-9_.:/-]+; "
                r"field=[A-Za-z0-9_.:/<>\[\]-]+; "
                r"chars=\d+; bytes=\d+; "
                r"ref=[^\]\s]+\]",
                text,
            )
            or re.fullmatch(
                r"\[LCM active replay placeholder: assistant output quarantined; "
                r"kind=quarantined_assistant_output; "
                r"reason=[A-Za-z0-9_.:/-]+; "
                r"scope=ignored_message_pattern; field=content; "
                r"chars=\d+; bytes=\d+; "
                r"sha256=[0-9a-f]{16}\]",
                text,
            )
        )

    def _stored_tail_for_sanitized_active_replay(
        self,
        stored_tail: list[tuple[str, str, str, str]],
        rows: list[Dict[str, Any]] | None,
    ) -> tuple[list[tuple[str, str, str, str]], list[Dict[str, Any]]]:
        """Mirror active-context cleanup for restart replay reconciliation.

        Raw storage remains lossless. This view is used only to reconcile a
        restarted process when the host replays sanitized active context where
        assistant rows may be removed or have internal content stripped.
        """
        sanitized_tail: list[tuple[str, str, str, str]] = []
        sanitized_rows = []
        for index, identity in enumerate(stored_tail):
            cleaned_identity = self._active_cleanup_replay_identity(identity)
            if cleaned_identity is not None:
                sanitized_tail.append(cleaned_identity)
                if rows:
                    sanitized_rows.append(rows[index])
        return sanitized_tail, sanitized_rows

    def _find_reconciled_cursor_for_store_tail(
        self,
        messages: List[Dict[str, Any]],
        stored_tail: list[tuple[str, str, str, str]],
        *,
        stored_tail_rows: list[Dict[str, Any]] | None = None,
        allow_empty_prefix: bool,
        session_count: int,
        raw_session_count: int,
    ) -> int | None:
        sanitized_replay_tail, sanitized_rows = self._stored_tail_for_sanitized_active_replay(stored_tail, stored_tail_rows)
        effective_session_count = len(sanitized_replay_tail)
        sanitized_tail_collapsed = len(sanitized_replay_tail) < len(stored_tail)
        boundary_messages = list(stored_tail_rows or [])
        if not boundary_messages:
            for role, content, tool_call_id, tool_calls in stored_tail:
                try:
                    decoded_tool_calls = json.loads(tool_calls) if tool_calls else []
                except (TypeError, ValueError, json.JSONDecodeError):
                    decoded_tool_calls = []
                boundary_messages.append({
                    "role": role,
                    "content": content,
                    "tool_call_id": tool_call_id,
                    "tool_calls": decoded_tool_calls,
                })

        def checked_cursor(cursor, candidate, *, sanitized=False):
            # Legacy equivalence cannot overrule contrary evidence on the
            # actual suffix it selected, even if the first tool group failed.
            if not stored_tail_rows or not any(m.get("tool_calls") for m in candidate):
                return cursor
            rows = sanitized_rows if sanitized else stored_tail_rows
            if sanitized and sanitized_tail_collapsed:
                # A corrupt or foreign payload cannot prove that a row was
                # reasoning-only and the host was allowed to omit it.
                visible = {id(row) for row in rows}
                for row in stored_tail_rows:
                    if id(row) not in visible and (
                        not self._same_replay_scope(row)
                        or (self._has_replay_reference(row) and self._full_replay_pair({}, row)[1] is None)
                    ):
                        return 0
            for msg, row in zip(reversed(candidate), reversed(rows)):
                if (not self._same_replay_scope(msg) or not self._same_replay_scope(row)
                        or not _same_replay_stamp(msg, row)
                        or (self._is_replayed_context_scaffold_message(messages[0])
                            and msg.get("role") == "tool" and _is_hermes_persisted_output_marker(msg.get("content"))
                            and is_externalized_placeholder(row.get("content"))
                            and self._saved_tool_replay_key(msg, row) is None)
                        or (self._has_replay_reference(row) and self._full_replay_pair(msg, row)[1] is None)):
                    return next((i for i, m in enumerate(messages[:cursor])
                                 if not self._is_replayed_context_scaffold_message(m)), cursor)
            # The fallback handles histories beyond the ordered window. A
            # matching redaction or repeat cannot prove an unanswered run.
            pending_start = len(candidate)
            while pending_start and candidate[pending_start - 1].get("role") == "user":
                pending_start -= 1
            if pending_start < len(candidate):
                prior = set()
                for index, msg in enumerate(candidate):
                    if msg.get("role") != "user":
                        continue
                    text = normalize_content_value(msg.get("content")) or ""
                    if index >= pending_start and (_has_lossy_sensitive_redaction(text) or text in prior):
                        # A host may reuse the same dict for repeated turns.
                        # Count from the matched end, skipping filtered rows.
                        pos = len(candidate) - 1
                        for i in range(cursor - 1, -1, -1):
                            if messages[i] is candidate[pos]:
                                if pos == pending_start:
                                    return i
                                pos -= 1
                        return 0
                    prior.add(text)
            return cursor

        effective_fresh_tail_count = self._fresh_tail_boundary(boundary_messages).count
        empty_prefix_cursor: int | None = None
        for cursor in range(len(messages), -1, -1):
            candidate_messages = messages[:cursor]
            candidate_visible_messages = [
                msg
                for msg in candidate_messages
                if not self._is_replayed_context_scaffold_message(msg)
                and not self._matches_ignore_message_patterns(msg)
            ]
            candidate_non_placeholder_messages = [
                msg
                for msg in candidate_visible_messages
                if not self._is_volatile_ignored_quarantine_placeholder(
                    msg,
                    text_content_for_pattern_matching(msg.get("content")) or "",
                )
                and not self._is_ignored_active_replay_placeholder(
                    msg,
                    text_content_for_pattern_matching(msg.get("content")) or "",
                )
                and not (
                    self._compiled_ignore_message_patterns
                    and self._is_quarantined_assistant_replay_identity(
                        self._message_replay_identity(msg)
                    )
                    and self._matches_ignore_message_patterns(msg, stored_row=True)
                )
            ]
            filtered_candidate_placeholders = len(candidate_non_placeholder_messages) < len(candidate_visible_messages)
            candidate_has_scaffold_evidence = any(
                self._is_replayed_context_scaffold_message(msg) for msg in candidate_messages
            )
            candidate_has_quarantined_replay_evidence = any(
                self._is_quarantined_assistant_replay_identity(self._message_replay_identity(msg))
                for msg in candidate_messages
            )
            candidate_identity_messages = (
                candidate_non_placeholder_messages
                if candidate_non_placeholder_messages or filtered_candidate_placeholders
                else candidate_visible_messages
            )
            candidate_visible_prefix = [
                self._message_replay_identity(msg)
                for msg in candidate_visible_messages
            ]
            candidate_prefix = [
                self._message_replay_identity(msg)
                for msg in candidate_identity_messages
            ]
            if not candidate_prefix:
                empty_prefix_cursor = cursor
                if allow_empty_prefix and (
                    not filtered_candidate_placeholders
                    or candidate_has_scaffold_evidence
                    or candidate_has_quarantined_replay_evidence
                ):
                    return cursor
                continue

            matches_sanitized_tail = (
                len(candidate_prefix) <= len(sanitized_replay_tail)
                and self._matches_store_tail_suffix(sanitized_replay_tail, candidate_prefix)
            )
            matches_raw_tail = self._matches_store_tail_suffix(stored_tail, candidate_prefix)
            matches_visible_sanitized_tail = (
                filtered_candidate_placeholders
                and bool(candidate_visible_prefix)
                and len(candidate_visible_prefix) <= len(sanitized_replay_tail)
                and self._matches_store_tail_suffix(sanitized_replay_tail, candidate_visible_prefix)
            )
            matches_visible_raw_tail = (
                filtered_candidate_placeholders
                and bool(candidate_visible_prefix)
                and self._matches_store_tail_suffix(stored_tail, candidate_visible_prefix)
            )
            early_candidate_has_unrecoverable_persisted_marker = any(
                str(msg.get("role") or "") == "tool"
                and _is_hermes_persisted_output_marker(normalize_content_value(msg.get("content")) or "")
                and recover_hermes_persisted_output_with_file_stat(
                    normalize_content_value(msg.get("content")) or ""
                )
                is None
                for msg in candidate_identity_messages
            )
            if (matches_visible_sanitized_tail or matches_visible_raw_tail) and not early_candidate_has_unrecoverable_persisted_marker:
                return checked_cursor(cursor, candidate_visible_messages, sanitized=not matches_visible_raw_tail)
            candidate_has_persisted_marker = any(
                str(msg.get("role") or "") == "tool"
                and _is_hermes_persisted_output_marker(normalize_content_value(msg.get("content")) or "")
                for msg in candidate_identity_messages
            )
            matches_durable_raw = self._matches_persisted_output_durable_full_replay(
                candidate_identity_messages,
                candidate_prefix,
                stored_tail,
                stored_tail_rows,
            )
            # When the host actually omitted reasoning, compare the saved
            # result and timestamps on the same visible rows. Require the
            # complete session and a row-bound file generation, not a suffix.
            matches_durable_persisted_output_full_replay = matches_durable_raw or (
                sanitized_tail_collapsed and candidate_has_persisted_marker
                and raw_session_count == len(stored_tail) and not candidate_has_scaffold_evidence
                and len(candidate_prefix) == len(sanitized_rows)
                and any(msg.get("tool_calls") for msg in candidate_identity_messages)
                and self._matches_persisted_output_durable_full_replay(
                    candidate_identity_messages, candidate_prefix, sanitized_replay_tail, sanitized_rows,
                )
                and all(self._saved_tool_replay_key(msg, row) is not None
                        for msg, row in zip(candidate_identity_messages, sanitized_rows)
                        if msg.get("role") == "tool" and _is_hermes_persisted_output_marker(msg.get("content")))
            )
            candidate_has_unrecoverable_persisted_marker = any(
                str(msg.get("role") or "") == "tool"
                and _is_hermes_persisted_output_marker(normalize_content_value(msg.get("content")) or "")
                and recover_hermes_persisted_output_with_file_stat(
                    normalize_content_value(msg.get("content")) or ""
                )
                is None
                for msg in candidate_identity_messages
            )
            matches_inline_generation_cleanup_tail = False
            if candidate_has_unrecoverable_persisted_marker:
                generationless_sanitized_tail = [
                    self._strip_inline_persisted_output_generation_identity(identity)
                    for identity in sanitized_replay_tail
                ]
                generationless_candidate_prefix = [
                    self._strip_inline_persisted_output_generation_identity(identity)
                    for identity in candidate_prefix
                ]
                matches_inline_generation_cleanup_tail = self._matches_store_tail_suffix(
                    generationless_sanitized_tail,
                    generationless_candidate_prefix,
                )
            raw_tail_suffix = stored_tail[-len(candidate_prefix) :] if matches_raw_tail else []
            raw_suffix_needs_cleanup_equivalence = any(
                self._active_cleanup_replay_identity(identity) != identity
                for identity in raw_tail_suffix
            )
            if (
                not matches_sanitized_tail
                and not matches_raw_tail
                and not matches_inline_generation_cleanup_tail
                and not matches_durable_persisted_output_full_replay
            ):
                continue

            # Matching a stored suffix is not enough evidence by itself.  A
            # gateway restart may provide only newly arrived delta messages; if
            # the first delta happens to repeat the durable tail, treating that
            # row as replay silently loses it.  Only advance the cursor when the
            # incoming prefix proves replay by covering the full durable session.
            # A system prompt is a strong anchor. Older/minimal transcripts can
            # start directly with user/assistant turns, so multi-row full replay
            # is accepted only when active cleanup did not collapse the durable
            # tail; otherwise a fresh delta can repeat the remaining visible
            # suffix and must be preserved.
            candidate_has_system = any(identity[0] == "system" for identity in candidate_prefix)
            candidate_dropped_quarantine_replay_placeholder = any(
                self._is_volatile_ignored_quarantine_placeholder(
                    msg,
                    text_content_for_pattern_matching(msg.get("content")) or "",
                )
                or self._is_ignored_active_replay_placeholder(
                    msg,
                    text_content_for_pattern_matching(msg.get("content")) or "",
                )
                or (
                    self._compiled_ignore_message_patterns
                    and self._is_quarantined_assistant_replay_identity(
                        self._message_replay_identity(msg)
                    )
                    and self._matches_ignore_message_patterns(msg, stored_row=True)
                )
                for msg in candidate_messages
            )
            has_quarantined_singleton_replay = (
                matches_sanitized_tail
                and len(candidate_prefix) == 1
                and effective_session_count == 1
                and self._is_quarantined_assistant_replay_identity(candidate_prefix[0])
                and self._is_quarantined_assistant_replay_identity(sanitized_replay_tail[0])
            )
            candidate_singleton_original_content = (
                normalize_content_value(candidate_identity_messages[0].get("content")) or ""
                if len(candidate_identity_messages) == 1
                else ""
            )
            has_externalized_singleton_replay = (
                matches_raw_tail
                and len(candidate_prefix) == 1
                and raw_session_count == 1
                and bool(extract_externalized_ref(candidate_singleton_original_content))
                and candidate_prefix == stored_tail
            )
            has_persisted_marker_singleton_replay = (
                matches_raw_tail
                and not candidate_has_unrecoverable_persisted_marker
                and len(candidate_prefix) == 1
                and raw_session_count == 1
                and candidate_prefix == stored_tail
                and candidate_prefix[0][0] == "tool"
                and _is_hermes_persisted_output_marker(candidate_singleton_original_content)
            )
            has_durable_persisted_marker_suffix_replay = (
                (matches_sanitized_tail or matches_raw_tail)
                and any(
                    str(msg.get("role") or "") == "tool"
                    and _is_hermes_persisted_output_marker(normalize_content_value(msg.get("content")) or "")
                    and self._has_durable_persisted_output_replay_identity(msg)
                    for msg in candidate_messages
                )
            )
            has_filtered_full_replay = (
                matches_sanitized_tail
                and candidate_dropped_quarantine_replay_placeholder
                and len(candidate_prefix) >= effective_session_count
                and effective_session_count > 0
            )
            has_inline_generation_cleanup_replay = (
                matches_inline_generation_cleanup_tail
                and candidate_has_unrecoverable_persisted_marker
                and len(candidate_prefix) >= effective_session_count
                and effective_session_count > 0
            )
            has_inline_persisted_generation_suffix_replay = (
                matches_sanitized_tail
                and any(
                    str(msg.get("role") or "") == "tool"
                    and _is_hermes_persisted_output_marker(normalize_content_value(msg.get("content")) or "")
                    and _has_inline_persisted_output_generation_metadata(normalize_content_value(msg.get("content")) or "")
                    for msg in candidate_identity_messages
                )
            )
            if candidate_has_unrecoverable_persisted_marker:
                continue
            has_raw_persisted_marker_exact_replay = (
                candidate_has_persisted_marker
                and not candidate_has_unrecoverable_persisted_marker
                and matches_raw_tail
                and candidate_prefix == stored_tail[-len(candidate_prefix) :]
            )
            has_persisted_marker_specific_replay_evidence = (
                not candidate_has_persisted_marker
                or has_durable_persisted_marker_suffix_replay
                or matches_durable_persisted_output_full_replay
                or has_inline_generation_cleanup_replay
                or has_inline_persisted_generation_suffix_replay
                or has_persisted_marker_singleton_replay
                or has_raw_persisted_marker_exact_replay
            )
            has_effective_full_replay = (
                has_persisted_marker_specific_replay_evidence
                and matches_sanitized_tail
                and len(candidate_prefix) >= effective_session_count
                and (
                    candidate_has_system
                    or (effective_session_count > 1 and not sanitized_tail_collapsed)
                    or has_quarantined_singleton_replay
                    or has_filtered_full_replay
                )
            )

            has_scaffold_evidence = any(
                self._is_replayed_context_scaffold_message(msg) for msg in candidate_messages
            )
            has_raw_full_replay = (
                has_persisted_marker_specific_replay_evidence
                and matches_raw_tail
                and not has_scaffold_evidence
                and len(candidate_messages) >= raw_session_count
                and raw_session_count > 1
            )
            has_preserved_objective_scaffold = any(
                str(msg.get("role") or "") != "system"
                and (normalize_content_value(msg.get("content")) or "").lstrip().startswith(
                    _PRESERVED_OBJECTIVE_CONTEXT_PREFIX
                )
                for msg in candidate_messages
            )
            candidate_suffix_has_user_turn = any(identity[0] == "user" for identity in candidate_prefix)
            has_scaffold_suffix_replay = (
                has_persisted_marker_specific_replay_evidence
                and matches_sanitized_tail
                and has_preserved_objective_scaffold
                and not candidate_suffix_has_user_turn
            )
            has_raw_cleanup_replay = (
                has_persisted_marker_specific_replay_evidence
                and matches_raw_tail
                and has_scaffold_evidence
                and cursor < len(messages)
                and len(candidate_prefix) >= max(1, effective_fresh_tail_count)
                and raw_suffix_needs_cleanup_equivalence
            )
            if (
                has_effective_full_replay
                or has_externalized_singleton_replay
                or has_persisted_marker_singleton_replay
                or has_durable_persisted_marker_suffix_replay
                or matches_durable_persisted_output_full_replay
                or has_inline_generation_cleanup_replay
                or has_inline_persisted_generation_suffix_replay
                or has_raw_full_replay
                or has_scaffold_suffix_replay
                or has_raw_cleanup_replay
            ):
                # Keep the row alignment that proved the match, even when the
                # saved result differs from its literal placeholder.
                return checked_cursor(
                    cursor, candidate_identity_messages,
                    sanitized=not (matches_raw_tail or matches_durable_raw),
                )
        return empty_prefix_cursor if allow_empty_prefix else None

    def _record_ingest_reconciliation(
        self,
        *,
        action: str,
        reason: str,
        cursor: int,
        incoming: int,
        session_count: int,
        stored_tail_count: int,
        effective_incoming: int | None = None,
    ) -> None:
        self._last_ingest_reconciliation = {
            "action": action,
            "reason": reason,
            "cursor": cursor,
            "incoming": incoming,
            "session_count": session_count,
            "stored_tail_count": stored_tail_count,
        }
        if effective_incoming is not None:
            self._last_ingest_reconciliation["effective_incoming"] = effective_incoming

    def _effective_replay_identities(
        self,
        messages: List[Dict[str, Any]],
    ) -> list[tuple[str, str, str, str]]:
        return [
            self._message_replay_identity(msg)
            for msg in messages
            if not self._is_replayed_context_scaffold_message(msg)
            and not self._matches_ignore_message_patterns(msg)
        ]

    def _is_suspicious_stale_no_overlap_snapshot(
        self,
        incoming_identities: list[tuple[str, str, str, str]],
        stored_tail: list[tuple[str, str, str, str]],
        stored_head: list[tuple[str, str, str, str]],
    ) -> bool:
        """Return true for short stale snapshots with no durable-tail overlap.

        A restarted gateway can hand LCM a stale, short in-memory snapshot from
        the beginning of a longer session.  When that snapshot has no overlap
        with the durable tail, appending it as a delta creates duplicate rows.
        Fail closed only when the short batch is proven stale by matching the
        contiguous durable-store prefix; singleton no-overlap deltas remain
        ambiguous and are preserved.
        """
        if len(incoming_identities) <= 1:
            return False
        if incoming_identities[0][0] != "system":
            return False
        if not stored_tail or len(incoming_identities) >= len(stored_tail):
            return False
        if set(incoming_identities).intersection(stored_tail):
            return False
        if len(incoming_identities) > len(stored_head):
            return False
        return stored_head[: len(incoming_identities)] == incoming_identities

    def _same_replay_scope(self, msg: Dict[str, Any]) -> bool:
        return (msg.get("session_id", self._session_id) == self._session_id
                and msg.get("conversation_id", self._conversation_id) == self._conversation_id)

    def _ordered_replay_key(
        self, msg: Dict[str, Any], *, stored: bool, full_replay: bool = False,
    ) -> _ReplayKey | None:
        if not self._same_replay_scope(msg):
            return None
        role = msg.get("role")
        content = msg.get("content")
        if isinstance(content, (list, dict)):
            # The store serializes content parts as canonical JSON, not a caption.
            try:
                content = json.dumps(content, ensure_ascii=False, sort_keys=True)
            except (TypeError, ValueError):
                return None
        if not isinstance(role, str) or not role or not (
            isinstance(content, str) or (role == "assistant" and content is None)
        ):
            return None
        content = content or ""
        calls = msg.get("tool_calls")

        if calls is not None and (not isinstance(calls, list) or any(not isinstance(call, dict) for call in calls)):
            return None
        # Keep argument strings literal; don't compare just call IDs or use the
        # legacy comparator's cleanup, redaction or payload equivalences here.
        try:
            call_key = json.dumps(calls, sort_keys=True, ensure_ascii=True) if calls else ""
        except (TypeError, ValueError):
            return None
        if any(extract_ingest_externalized_refs(value) for value in (content, call_key)):
            return None
        if _is_hermes_persisted_output_marker(content) or (not stored and is_externalized_placeholder(content)):
            return None
        # A lossy projection can only supply context in a complete replay.
        if not full_replay and (_has_lossy_sensitive_redaction(call_key) or _has_lossy_sensitive_redaction(content)):
            return None
        if stored:
            observed_at = msg.get("observed_at") if msg.get("observed_at_source") == "host_message_timestamp" else None
        else:
            observed_at = _normalize_observed_at(msg.get("timestamp"))
        return _ReplayKey(role, content, msg.get("tool_call_id"), call_key, msg.get("tool_name"), observed_at)

    @staticmethod
    def _has_replay_reference(row: Dict[str, Any]) -> bool:
        content = row.get("content") or ""
        return bool(is_externalized_placeholder(content) or extract_ingest_externalized_refs(content)
                    or extract_ingest_externalized_refs(str(row.get("tool_calls") or "")))

    def _full_replay_pair(
        self, message: Dict[str, Any], row: Dict[str, Any],
    ) -> tuple[_ReplayKey | None, _ReplayKey | None]:
        """Compare ingest's protected view with the corresponding verified durable row.

        Never open a reference supplied by the caller. A returned placeholder
        can stand for the original only when it is exactly the stored marker.
        """
        if not self._same_replay_scope(row) or not self._same_replay_scope(message):
            return None, None
        role = row.get("role")
        scope = dict(role=role, session_id=self._session_id, config=self._config, hermes_home=self._hermes_home)
        content = row.get("content") or ""
        calls = row.get("tool_calls")
        if is_externalized_placeholder(content):
            content = self._open_replay_payload(content, role=role, call_id=row.get("tool_call_id"))
            if content is None:
                return None, None
        elif extract_ingest_externalized_refs(content):
            if role == "assistant":
                # An omitted reasoning row can be paired with a different
                # input shape. Restore parts using the stored representation.
                content = self._identity_content_for_active_cleanup(content)
            elif isinstance(message.get("content"), (list, dict)):
                try:
                    content = json.loads(content)
                except (TypeError, ValueError, RecursionError):
                    return None, None
            content = restore_verified_replay_value(content, parse_json_strings=False, **scope)
        if calls:
            calls = restore_verified_replay_value(calls, parse_json_strings=True, **scope)
        durable = self._ordered_replay_key(dict(row, content=content, tool_calls=calls), stored=True, full_replay=True)
        if durable is None:
            return None, None
        view = dict(message)
        if content != row.get("content") and normalize_content_value(view.get("content")) == row.get("content"):
            view["content"] = content
        if calls != row.get("tool_calls"):
            # Protection compacts parsed JSON when replacing a leaf. Only
            # permit this equivalence after validating the saved references.
            if (view.get("tool_calls") == row.get("tool_calls")
                    or self._stable_tool_calls_identity(view.get("tool_calls")) == self._stable_tool_calls_identity(calls)):
                view["tool_calls"] = calls
        return self._ordered_replay_key(view, stored=False, full_replay=True), durable

    def _saved_tool_replay_key(self, msg: Dict[str, Any], row: Dict[str, Any]) -> _ReplayKey | None:
        """Bind a compacted host marker to this row, not another result for the same call."""
        if (row.get("role") != "tool" or not self._same_replay_scope(row) or not self._same_replay_scope(msg)
                or msg.get("tool_call_id") != row.get("tool_call_id")):
            return None
        marker = msg["content"]
        live = recover_hermes_persisted_output_with_file_stat(marker)
        if live is None:
            return None
        content, stat = live
        verified = verified_externalized_replay_content(
            row["content"], role="tool", call_id=row.get("tool_call_id"),
            session_id=self._session_id, config=self._config, hermes_home=self._hermes_home,
            preview_sha256=_persisted_output_preview_prefix_digest(marker),
            saved_generation={
                "source_path": _persisted_output_saved_path(marker), "expected_chars": len(content),
                "file_size": stat["size"], "file_mtime_ns": stat["mtime_ns"], "file_ctime_ns": stat["ctime_ns"],
            },
        )
        # Ingest may have protected the payload. The exact live file generation
        # above is mandatory even when two values have the same protected text.
        if verified is None or (content != verified and not self._recovered_content_matches_durable_identity(content, verified)):
            return None
        # Compare the envelope separately; do not interpret tool output as a reference.
        key = self._ordered_replay_key(dict(msg, content=""), stored=False)
        return key._replace(content=row["content"]) if key else None

    def _same_replay_payload(self, key: _ReplayKey, durable: _ReplayKey) -> bool:
        if (key.role != durable.role or key.call_id != durable.call_id
                or key.calls != durable.calls or key.tool_name != durable.tool_name):
            return False
        if key.content == durable.content:
            return True
        if is_externalized_placeholder(key.content):
            return False  # an unopened placeholder never equals an opened original
        original = durable.content
        if is_externalized_placeholder(original):
            original = self._open_replay_payload(original, role=key.role, call_id=key.call_id)
            if original is None:
                return False
            if key.content == original:
                return True
        if key.role == "tool" and key.call_id and original:
            # Host context pruning replaces an old tool result with a one-line
            # stub naming a byte-exact archive under <home>/cache/pruned/. The
            # archived bytes, not the stub text, are the occurrence evidence.
            archived = self._host_pruned_archive_content(key.content)
            if archived is not None and archived == original:
                return True
            # The host saves a multimodal tool result as text only: text parts
            # verbatim, each image as a "[screenshot]" line. The live row kept
            # the parts list, so render it the same way and compare exactly.
            projected = _host_durable_parts_text(original)
            if projected is not None and projected == key.content:
                return True
        return False

    def _cleanup_replay_matches(self, i, j, key, durable, matches) -> bool:
        """True when the host's reasoning cleanup of ``durable`` explains the mismatch."""
        if durable is None or durable.role != "assistant" or durable.call_id:
            return False
        cleaned = self._active_cleanup_replay_identity(("assistant", durable.content, "", durable.calls))
        if cleaned is None:
            # The host can omit a stored row entirely; the walk handles that.
            return not durable.calls and not (key.content == durable.content and key.role == durable.role)
        return cleaned[1] != durable.content and matches(i, j, key, durable._replace(content=cleaned[1]))

    def _store_only_replay_copy(self, stored: list, begin: int, j: int) -> int:
        """Length of an unstamped stored copy at ``j`` of the rows just before it, or 0.

        Older builds re-appended replayed rows. Such a copy repeats the ``n``
        stored rows immediately before ``j`` (those the walk has already
        verified). Its assistant and tool rows carry no host stamp, and a user
        row keeps the original's host stamp, so a row with a *different* host
        stamp is a new occurrence and never part of a copy. The shortest such
        ``n`` is returned.
        """
        head = stored[j] if j < len(stored) else None
        if head is None or (head.role != "user" and head.observed_at is not None):
            return 0  # a stamped assistant or tool row is never part of a copy
        # A copy must fit before the row the caller then matches after it, and
        # cannot be longer than the rows before it.
        end = j
        while end < len(stored) and stored[end] is not None and end - j <= j - begin:
            end += 1
        for n in range(1, min(j - begin, end - j - 1) + 1):
            first = stored[j - n]
            if (first is None or (first.role, first.call_id, first.calls, first.tool_name)
                    != (head.role, head.call_id, head.calls, head.tool_name)
                    or (head.role == "user" and first.observed_at != head.observed_at)):
                continue
            # The rows just before and at the end of the copy must pair up too:
            # a cheap check before any payload is opened.
            last, last_copy = stored[j - 1], stored[j + n - 1]
            if (last is None or (last.role, last.call_id, last.calls, last.tool_name)
                    != (last_copy.role, last_copy.call_id, last_copy.calls, last_copy.tool_name)):
                continue
            if self._replay_scan_budget < 1:
                return 0
            self._replay_scan_budget -= 1
            if first.content != head.content and not (
                    self._same_replay_payload(first, head) or self._same_replay_payload(head, first)):
                continue
            if self._replay_scan_budget < n:
                self._replay_scan_budget = 0
                return 0
            self._replay_scan_budget -= n
            original, copy = stored[j - n:j], stored[j:j + n]
            # Assistant and tool rows in an older build's copy carry no host
            # stamp; a user row carries exactly the original's stamp. Anything
            # else (a stamp of its own, an unstamped user row) is a distinct
            # occurrence and never a copy.
            if any(old is None or ((new.observed_at != old.observed_at) if new.role == "user" else (new.observed_at is not None))
                   for old, new in zip(original, copy)):
                continue
            if self._compatible_replay_window(original, copy):
                return n
        return 0

    def _host_pruned_archive_content(self, content: str) -> str | None:
        """Read the original of a host prune stub, or None when it cannot be verified.

        Only a short stub whose pointer names a regular file directly inside
        this Hermes home's ``cache/pruned`` directory is accepted, and only up
        to a bounded size. Anything else (another home, a symlink escape, a
        missing or swept file, an oversize archive) proves nothing, so the row
        stays unmatched and is stored.
        """
        if not isinstance(content, str) or len(content) > _PRUNE_STUB_MAX_CHARS:
            return None
        # The pointer ends the stub (hermes-agent tools/results.py _with_pointer),
        # optionally followed only by the attached Skill Safety Rule.
        matches = list(_PRUNE_POINTER_RE.finditer(content))
        if len(matches) != 1 or not self._hermes_home:
            return None
        match = matches[0]
        rest = content[match.end():]
        if rest and not rest.startswith("\n\n"):
            return None
        cache = getattr(self, "_pruned_archive_cache", None)
        pointer = match.group(1)
        if cache is not None and pointer in cache:
            return cache[pointer]
        result = None
        try:
            root = (Path(self._hermes_home).expanduser() / "cache" / "pruned").resolve(strict=True)
            candidate = Path(pointer).expanduser()
            if (candidate.is_absolute() and candidate.name == match.group(2)
                    and candidate.parent.resolve(strict=True) == root):
                fd = os.open(candidate, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                with os.fdopen(fd, "rb") as handle:
                    info = os.fstat(handle.fileno())
                    if stat.S_ISREG(info.st_mode) and info.st_size <= _PRUNE_ARCHIVE_MAX_BYTES:
                        data = handle.read(_PRUNE_ARCHIVE_MAX_BYTES + 1)
                        if len(data) <= _PRUNE_ARCHIVE_MAX_BYTES:
                            result = data.decode("utf-8")
        except (OSError, ValueError, UnicodeDecodeError):
            result = None
        if cache is not None and len(cache) < 4096:
            cache[pointer] = result
        return result

    def _verified_ordered_replay_prefix(
        self, messages: List[Dict[str, Any]], *, projected_messages: List[Dict[str, Any]],
        ignored: list[bool], session_count: int,
    ) -> tuple[int, int] | None:
        """Walk one alignment, retaining the last independently proven boundary.

        Exact groups survive a trailing store-only orphan. Protected projections
        may extend them only when the same walk reaches the durable end. Never
        splice two independent matches or let a shorter literal scan win.
        """
        # Never replace a longer exact full-history match with a truncated
        # one. Leave larger batches to the existing head/tail reconciler.
        if len(messages) > _ORDERED_REPLAY_MAX_ROWS:
            return None
        window_rows = min(max(2 * len(messages), _ORDERED_REPLAY_MIN_ROWS), _ORDERED_REPLAY_MAX_ROWS)
        start = 0
        while start < len(messages) and self._is_replayed_context_scaffold_message(messages[start]):
            start += 1
        # Keep source positions even when a result is filtered: we still need
        # to check its place in the group, but it contributes no row or stamp.
        positions = [i for i in range(start, len(messages)) if not ignored[i]]
        incoming = [messages[i] for i in positions]
        first_call = next((i for i, msg in enumerate(incoming) if msg.get("tool_calls")), None)
        if first_call is None:
            return None
        keys = [self._ordered_replay_key(msg, stored=False) for msg in incoming]

        rows = (self._store.get_session_tail if start else self._store.get_session_messages)(
            self._session_id, limit=window_rows + (1 if start else 0),
        )
        complete_window = bool(start) or len(rows) == session_count
        # Uncompacted rows older than the window can hold another occurrence of
        # the first call, so the anchors found here are not all of them.
        tail_truncated = bool(start) and len(rows) > window_rows and rows[0]["store_id"] > self._last_compacted_store_id
        if start:
            rows = rows[-window_rows:]
        if start:
            # The summary has already replaced these rows. Per-turn IDs
            # such as terminal:0 may recur in a genuinely new turn.
            rows = [row for row in rows if row["store_id"] > self._last_compacted_store_id]
            if not rows:
                return start, 0
        if self._compiled_ignore_message_patterns:
            rows = [row for row in rows if not self._matches_ignore_message_patterns(row, stored_row=True)]
        stored = [self._ordered_replay_key(row, stored=True) for row in rows]

        def matches(i, j, key, durable) -> bool:
            return (key is not None and durable is not None
                    and _same_replay_stamp(incoming[i], rows[j])
                    and self._same_replay_payload(key, durable))

        offset = 0
        anchors = []
        if start:
            anchors = [i for i, row_key in enumerate(stored) if matches(first_call, i, keys[first_call], row_key)]
            if not anchors or anchors[0] < first_call:
                return None
            offset = anchors[-1] - first_call

        def checkpoints(begin: int, store_begin: int, seen: set[str], *, after_gap: bool = False,
                        verify_start: bool = False):
            pending: set[str] = set()
            group: set[str] = set()
            prior_users: set[str] = set()
            calls_seen: dict[str, list[_CallOccurrence]] = {}
            ordinary_results: dict[str, _CallOccurrence] = {}
            literal_results: dict[tuple[int, str], str] = {}
            awaiting_result: dict[str, list[_CallOccurrence]] = {}
            request_stamp = None
            occurrence = _CallOccurrence(-1, None, None)
            separator = -1
            distinguished = False
            needs_end = verify_start
            needs_anchor = False
            verified_saved = False
            can_close = complete_window and not after_gap and (not start or len(anchors) == 1 or verify_start)

            def can_credit() -> bool:
                return not awaiting_result and (distinguished or (not verify_start and (not needs_anchor or verified_saved)))

            def unanswered_end(matched_end: int) -> int:
                # Omitting the last assistant does not undo a matched user run.
                # One ambiguous request makes the whole run uncertain.
                if ambiguous_user or (start and not verified_saved):
                    return answered
                return matched_end

            i, j = begin, store_begin
            answered = begin
            ambiguous_user = False
            lossy_user = False
            unstamped_user = False
            copy_skipped = False
            while j < len(stored) and (i < len(keys) or (can_close and answered and not pending)):
                msg = incoming[i] if i < len(keys) else {}
                key = keys[i] if i < len(keys) else None
                durable = stored[j]
                saved_result = False
                at_end = can_close and j + 1 == len(rows)
                if (pending and msg.get("role") == "tool"
                        and _is_hermes_persisted_output_marker(msg.get("content"))):
                    key = self._saved_tool_replay_key(msg, rows[j])
                    if key is None:
                        break
                    saved_result = True
                    # A full transcript can contain multiple attempts at the
                    # same file-backed call. Verify the entire series together.
                    needs_end |= not start
                matched = matches(i, j, key, durable)
                if not matched and not saved_result:
                    # Only the aligned durable row can supply a reference. The
                    # original message still owns scope, position and timestamp.
                    projected = projected_messages[positions[i]] if i < len(keys) else {}
                    if self._has_replay_reference(rows[j]) or key is None or durable is None or projected != msg:
                        # Cleanup must see the verified content too, even when
                        # it does not match until reasoning has been stripped.
                        key, durable = self._full_replay_pair(projected, rows[j])
                        matched = matches(i, j, key, durable)
                        needs_end = True
                if (not matched and not saved_result and seen and not pending and key is not None
                        and not self._cleanup_replay_matches(i, j, key, durable, matches)):
                    # An older build re-appended part of a turn this walk just
                    # verified: a copy of the preceding stored rows. The host
                    # history holds those rows once, so step over the
                    # store-only copy. Tried only after the full-payload and
                    # reasoning-cleanup projections fail. Every incoming row
                    # must still match its own stored row; none is skipped.
                    copy = self._store_only_replay_copy(stored, store_begin, j)
                    if copy and j + copy < len(stored) and matches(i, j + copy, key, stored[j + copy]):
                        j += copy
                        durable = stored[j]
                        at_end = can_close and j + 1 == len(rows)
                        matched = True
                        # Credit nothing after a skipped copy unless this same
                        # walk then reaches the end of the stored tail.
                        copy_skipped = True
                if not matched:
                    # The host can strip internal reasoning from a stored reply
                    # or omit it entirely. Only project the durable side, after
                    # a proven group and on an unambiguous alignment.
                    if ((start and not can_close) or not seen or pending or not self._same_replay_scope(msg)
                            or durable is None or durable.role != "assistant" or durable.call_id):
                        break
                    cleaned = self._active_cleanup_replay_identity(("assistant", durable.content, "", durable.calls))
                    if cleaned is None:
                        if durable.calls or (key and key.content == durable.content and key.role == durable.role):
                            break  # A conflicting timestamp is not an omitted row.
                        j += 1
                        if at_end and answered and can_credit():
                            yield unanswered_end(i), j
                        continue
                    if cleaned[1] == durable.content or not matches(i, j, key, durable._replace(content=cleaned[1])):
                        break
                    if verify_start and not durable.calls and cleaned[1] and not _has_lossy_sensitive_redaction(durable.content):
                        # Cleanup of a *different* intervening group can also
                        # identify a compacted replay, never a partial prefix.
                        separator = occurrence.index
                if key is None or durable is None:
                    break
                role, _, call_id, call_key, _, _ = key
                # A timestamp added by the loader, or stripped on gateway
                # replay, can be compatible without identifying an occurrence.
                stamp = key.observed_at if key.observed_at == durable.observed_at else None
                if (self._config.sensitive_patterns_enabled and (call_key or role == "tool")
                        and (_has_lossy_sensitive_redaction(key.content) or _has_lossy_sensitive_redaction(call_key))
                        and (not seen or at_end)):
                    break  # Never establish a replay or end it on a lossy tool identity.
                boundary = False
                if pending:
                    if role != "tool" or not isinstance(call_id, str) or call_id not in pending or call_key:
                        break
                    # A reused call can have a genuinely different result. Only
                    # its own aligned literal result can prove this, never a
                    # sibling, a projection, a missing result or a later turn.
                    literal = (not saved_result and key is keys[i] and durable is stored[j]
                               and key.content == durable.content and bool(key.content))
                    if literal:
                        literal_results[occurrence.index, call_id] = key.content
                    if call_id in awaiting_result:
                        unresolved = awaiting_result.pop(call_id)
                        if not literal or any(literal_results.get((old.index, call_id)) in (None, key.content)
                                              for old in unresolved):
                            return
                        distinguished |= any(old.index == first_call for old in unresolved)
                    if saved_result:
                        verified_saved = True
                        separator = occurrence.index
                    else:
                        if call_id in ordinary_results:
                            if after_gap:
                                break
                            # A compacted suffix needs independent evidence for
                            # a reused ID even when the arguments have changed.
                            if start and not occurrence.distinct_from(ordinary_results[call_id], separator):
                                needs_anchor = True
                            needs_end = True
                        ordinary_results[call_id] = occurrence
                    pending.remove(call_id)
                    if not pending:
                        seen.update(group)
                        boundary = True
                elif role == "assistant" and call_key and not call_id:
                    ids = [call.get("id") for call in incoming[i]["tool_calls"]]
                    if any(not isinstance(value, str) or not value.strip() for value in ids):
                        break
                    group = set(ids)
                    if len(group) != len(ids):
                        break
                    # Compare individual calls, not just IDs or the surrounding
                    # batch. A new sibling cannot disambiguate an identical call.
                    signatures = {call["id"]: json.dumps(call, sort_keys=True) for call in json.loads(call_key)}
                    occurrence = _CallOccurrence(i, request_stamp, stamp)
                    if after_gap and group & seen:
                        break
                    # A saved result from the repeated call itself (or one of
                    # its siblings) is not an independent intervening group.
                    for result_id, signature in signatures.items():
                        previous = calls_seen.setdefault(signature, [])
                        if previous:
                            unresolved = [old for old in previous if not occurrence.distinct_from(old, separator)]
                            if unresolved:
                                awaiting_result[result_id] = unresolved
                            else:
                                distinguished |= first_call == previous[0].index
                            needs_end = True
                        previous.append(occurrence)
                    pending = group.copy()
                    # An ignored result can account for its own ID only in the
                    # contiguous raw result block. Never use it as an anchor.
                    result = positions[i] + 1
                    while result < len(messages) and messages[result].get("role") == "tool":
                        if ignored[result]:
                            result_id = messages[result].get("tool_call_id")
                            if (not self._same_replay_scope(messages[result]) or not isinstance(result_id, str)
                                    or result_id not in pending or messages[result].get("tool_calls")):
                                return
                            if result_id in awaiting_result:
                                return
                            pending.remove(result_id)
                            needs_end = True
                        result += 1
                elif role == "tool" or call_id or call_key:
                    break
                elif seen and role == "assistant":
                    # Retain proof of an answered exchange even if the next
                    # request is edited, newly stamped or otherwise ambiguous.
                    boundary = True
                if role == "user":
                    request_stamp = stamp
                    lossy_user |= _has_lossy_sensitive_redaction(key.content)
                    ambiguous_user |= lossy_user or key.content in prior_users
                    unstamped_user |= stamp is None
                    prior_users.add(key.content)
                if boundary:
                    answered = i + 1
                    ambiguous_user = False
                    lossy_user = False
                    unstamped_user = False
                elif seen and at_end and (call_key or role == "tool") and not lossy_user:
                    # The last stored call can still be awaiting a result, or
                    # have only filtered results. Never consume a future row.
                    boundary = True
                elif seen and at_end and not pending and not call_key and (not start or verified_saved or (
                        role == "user" and not unstamped_user and not lossy_user and not ambiguous_user)):
                    # After a compacted scaffold, an unanswered trailing request
                    # is normally indistinguishable from the user sending it
                    # again. When every unanswered request since the last
                    # answer carries the same host message timestamp on both
                    # sides, and none repeats earlier text, the timestamps
                    # identify the occurrences, so they close too.
                    identified = role == "user" and not unstamped_user and not lossy_user and not ambiguous_user
                    if can_credit() and (end := (i + 1 if identified else unanswered_end(i + 1))):
                        yield end, j + 1
                    return
                if (boundary and (not needs_end or at_end) and can_credit()
                        and (not copy_skipped or (complete_window and j + 1 == len(rows)))):
                    yield i + 1, j + 1
                i += 1
                j += 1

        if len(anchors) > 1:
            # A recurring first call can also match the last turn. Accept the
            # earlier alignment only if a distinct occurrence is verified on
            # the same uninterrupted walk through the end of the fresh tail.
            for cursor, _ in checkpoints(0, anchors[0] - first_call, set(), verify_start=True):
                return positions[cursor - 1] + 1, len(rows)

        seen: set[str] = set()
        ends = list(checkpoints(0, offset, seen))
        if not ends:
            return None
        cursor, durable_end = ends[-1]

        if start and cursor < len(keys) and durable_end < len(rows):
            # The walk proved an answered boundary and stopped where the store
            # holds only unanswered requests (the chat was evicted before the
            # reply). Credit those trailing stored requests only when the
            # replay repeats each one, in order, with the same host message
            # timestamp and no tool envelope, and none of their texts repeats
            # another request in this replay. Anything else stays unmatched.
            # The earlier-anchor check below still applies.
            extra = len(rows) - durable_end
            tail_keys, tail_rows = keys[cursor:cursor + extra], stored[durable_end:]
            earlier_texts = {k.content for k in keys[:cursor] if k is not None and k.role == "user"}
            tail_texts = [k.content for k in tail_keys if k is not None]
            if (len(tail_keys) == extra and len(set(tail_texts)) == extra
                    and not earlier_texts.intersection(tail_texts) and all(
                        key is not None and durable is not None and key.role == durable.role == "user"
                        and not (key.call_id or key.calls or key.tool_name)
                        and not (durable.call_id or durable.calls or durable.tool_name)
                        and key.observed_at is not None and key.observed_at == durable.observed_at
                        and _same_replay_stamp(incoming[cursor + k], rows[durable_end + k])
                        and key.content == durable.content and not _has_lossy_sensitive_redaction(key.content)
                        and self._same_replay_scope(incoming[cursor + k])
                        for k, (key, durable) in enumerate(zip(tail_keys, tail_rows)))):
                cursor, durable_end = cursor + extra, len(rows)
        if not start and cursor < len(keys) and durable_end < len(rows):
            # Older buggy ingests can have appended a second copy of the durable
            # head. Cross at most one gap, only if it is itself a literal copy
            # ending on an already verified tool boundary. Never skip incoming
            # rows on the strength of this store-only copy.
            overlap = 0
            for durable, extra in zip(stored[:durable_end], stored[durable_end:]):
                if durable is None or durable != extra:
                    break
                overlap += 1
            duplicate = max((end for _, end in ends if end <= overlap), default=0)
            if duplicate:
                gap_end = durable_end + duplicate
                # A literal repeated suffix present on both sides covers the
                # store, but the later occurrence still needs to be retained.
                # A store-only copy cannot, by itself, prove a replay.
                if gap_end == len(rows) and keys[cursor:cursor + duplicate] == stored[durable_end:]:
                    durable_end = gap_end
                for next_cursor, next_end in checkpoints(cursor, gap_end, seen, after_gap=True):
                    cursor, durable_end = next_cursor, next_end

        # A cold ingest can be a delta, even when a whole sequence of calls,
        # results and replies recurs verbatim at the head. A bounded scan is
        # not the end of the session. Fall back to the durable tail unless
        # we covered the history or the host identifies the occurrence.
        if not start and not (complete_window and durable_end == len(rows)):
            head, first = keys[0], stored[0]
            if not (head and first and head.role == "user" and head.observed_at is not None
                    and head.observed_at == first.observed_at):
                return None

        # A recurring first call means the store holds more than one candidate
        # alignment. Unless the chosen window is identified, every earlier
        # occurrence must itself agree with this replay, row for row, as far
        # as it reaches before the next one begins (older builds appended
        # exactly such literal copies). An earlier occurrence that differs
        # (another result for a reused per-turn ID, an edited turn) makes an
        # unidentified replay indistinguishable from a genuinely new turn, so
        # nothing is credited and the rows are stored.
        #
        # A window is identified when it contains host-stamped requests with the
        # same timestamp on both sides (see _replay_window_identified for how
        # many). An identified window that also reaches the durable end needs no
        # agreement from earlier occurrences.
        # The host replays its history in order, so a request carrying a
        # stored request's own host timestamp is that stored row, and the
        # rows the replay puts before it are the rows the store holds before
        # it. A whole-second stamp alone can collide with a quick resend, so
        # it never identifies a window by itself.
        #
        # Rows cut off before the window can hold an occurrence nobody compared,
        # and a match far behind the durable end that stops short of it can be
        # an old turn the new one happens to repeat. Both need identification.
        if start:
            identified = self._replay_window_identified(keys[:cursor], stored[offset:durable_end])
            at_durable_end = durable_end == len(rows)
            if not identified and durable_end < len(rows) - _ORDERED_REPLAY_MIN_ROWS:
                return None
            if tail_truncated and not identified:
                return None
            if not (identified and at_durable_end) and any(
                not self._earlier_occurrence_matches_replay(rows, stored, keys, incoming, a - first_call, span)
                for a, span in _earlier_anchor_spans(anchors, cursor)
            ):
                return None
        return positions[cursor - 1] + 1, len(rows)

    @staticmethod
    def _replay_window_identified(keys: list, window: list) -> bool:
        """True when host-stamped requests in ``keys`` identify ``window``.

        A request identifies the window when the same (text, host timestamp)
        occurs in it. Hosts with sub-second timestamps make a collision with a
        genuinely new message implausible, so one such request suffices. A
        whole-second timestamp (Telegram) can collide with a quick resend of
        the same text, so requests from at least two different seconds must
        match.
        """
        stamped = {
            (key.content, key.observed_at) for key in keys
            if key is not None and key.role == "user" and key.observed_at is not None and key.content
            and not _has_lossy_sensitive_redaction(key.content)
        }
        found = {
            (row.content, row.observed_at) for row in window
            if row is not None and row.role == "user" and (row.content, row.observed_at) in stamped
        }
        return any(stamp != int(stamp) for _, stamp in found) or len({stamp for _, stamp in found}) >= 2

    def _earlier_occurrence_matches_replay(self, rows, stored, keys, incoming, begin: int, span: int) -> bool:
        """True when stored rows ``begin:begin+span`` are a literal copy of incoming ``0:span``."""
        if begin < 0 or begin + span > len(stored) or span > len(keys):
            return False
        for k in range(span):
            key, durable = keys[k], stored[begin + k]
            if key is None or durable is None:
                return False  # an unkeyable row proves nothing; fail closed
            if not (_same_replay_stamp(incoming[k], rows[begin + k]) and self._same_replay_payload(key, durable)):
                return False
            if key.role == "user" and key.observed_at != durable.observed_at:
                return False
        return True

    def _messages_to_store(
        self, messages: List[Dict[str, Any]], cursor: int, *, replay_messages: List[Dict[str, Any]],
        ignored: list[bool], resumed: bool,
    ) -> list[int]:
        """Positions of the messages this chat has not stored yet.

        ``cursor`` is only a first guess: the text match's on a resume, else
        the end of what this engine stored. Each message with a host ID is then
        judged on its own, so one message the host changed says nothing about
        its neighbours, and its row can sit anywhere in the store.

        Before the cursor, a message is stored when its ID was never recorded
        or its content changed under that ID. From the cursor on, it is stored
        unless a row provably holds it. A failed check keeps the cursor.
        """
        n = len(messages)
        try:
            missing = self._unrecorded_messages(messages, cursor, replay_messages, ignored) if resumed else set()
            held = self._rows_of_messages(messages[cursor:], replay_messages[cursor:])
            found = {at for at in range(cursor, n) if held.get(id(messages[at]))}
            # Once a message before the cursor turns out to be new, the text
            # match proves nothing about the messages without an ID behind it.
            doubted = range(min(missing), cursor) if missing else range(0)
            unnamed = [at for at in (*doubted, *range(cursor, n)) if host_message_identity(messages[at]) is None
                       and not ignored[at] and not self._is_replayed_context_scaffold_message(replay_messages[at])
                       and not self._is_generated_replay_placeholder(messages[at], replay_messages[at])]
            if unnamed and (resumed or found):
                known = self._rows_of_unnamed_messages(messages, replay_messages)
                found |= {at for at in unnamed if at >= cursor and id(messages[at]) in known}
                missing |= {at for at in unnamed if at < cursor and id(messages[at]) not in known}
            first = int(bool(n) and messages[0].get("role") == "system")
            if cursor <= first < n and self._is_own_summary(messages[first]):
                found.add(first)  # LCM opens a chat with one summary; a second is somebody quoting it
        except Exception as exc:
            logger.warning("LCM host message ID check failed; keeping the cursor: %s", exc)
            return list(range(cursor, n))
        if resumed and (missing or found):
            self._record_ingest_reconciliation(
                action="reconciled", reason="host message ids", cursor=cursor, incoming=n,
                session_count=self._store.get_session_count(self._session_id), stored_tail_count=len(found),
            )
        return sorted(missing | (set(range(cursor, n)) - found))

    def _rows_of_unnamed_messages(self, messages, views) -> Dict[int, Dict[str, Any]]:
        """For messages without a host ID, by ``id``, the row without one that holds each.

        Only the place in the chat can tell equal texts apart. The stored
        messages with an ID are fixed points: a row belongs to a message when it
        follows the row of the message before it and precedes the next fixed
        point. A message LCM stored late, after a change, has its row further
        back. What follows a message that is not stored is new as well. Each row
        is used once, and without a fixed point nothing is known.
        """
        if all(host_message_identity(msg) is not None for msg in messages):
            return {}
        held = self._rows_of_messages(messages, views)
        if not held:
            return {}
        named_rows = self._store.rows_with_host_ids(self._session_id)
        here = _normalize_conversation_id_value(self._conversation_id)
        free: dict[tuple, list] = {}
        for row in self._store.get_session_tail(self._session_id, limit=max(len(messages) * 4, 64)):
            if row["store_id"] not in named_rows and _normalize_conversation_id_value(row.get("conversation_id")) == here:
                free.setdefault(self._message_replay_identity(row, stored_row=True), []).append(row)
        redacting = self._config.sensitive_patterns_enabled
        found: Dict[int, Dict[str, Any]] = {}
        for late in (False, True):
            after: int | None = self._last_compacted_store_id
            for at, (msg, view) in enumerate(zip(messages, views)):
                if id(msg) in held:
                    after = min(row["store_id"] for row in held[id(msg)])
                    continue
                if host_message_identity(msg) is not None:
                    after = None
                    continue
                if id(msg) in found:
                    after = found[id(msg)]["store_id"]
                    continue
                if after is None or self._is_replayed_context_scaffold_message(view):
                    continue
                ahead = next((held[id(m)] for m in messages[at + 1:] if id(m) in held), [])
                end = min((row["store_id"] for row in ahead if row["store_id"] > after), default=None)
                rows = free.get(self._message_replay_identity(view), [])
                fits = [row for row in rows if row["store_id"] > after and (late or end is None or row["store_id"] < end)
                        and _same_replay_stamp(msg, row) and self._stored_payloads_verified(row, msg)]
                # The secret behind equal redacted text may differ: one row is no proof, two end the repeats.
                changed = (view.get("content"), view.get("tool_calls")) != (msg.get("content"), msg.get("tool_calls"))
                needed = 2 if redacting and changed else 1
                if len(fits) < needed:
                    after = None
                    continue
                for row in fits[:needed]:
                    rows.remove(row)
                found[id(msg)] = fits[needed - 1]
                after = found[id(msg)]["store_id"]
        return found

    def _unrecorded_messages(self, messages, cursor: int, replay_messages, ignored) -> set[int]:
        """Positions before ``cursor`` of messages the text match passed although they were never stored.

        A chat with no recorded ID at all was stored by an older build: there
        the text match is trusted once, and the IDs it passed are recorded.
        """
        # Judge scaffolds on the view the text match used: a quarantined
        # reply that merely opens like one is a message.
        start = 0
        while start < len(messages) and self._is_replayed_context_scaffold_message(replay_messages[start]):
            start += 1
        named: dict[int, tuple[str, str]] = {}
        for at in range(start, cursor):
            # Ingest drops these on every resume, so a missing row means nothing.
            if ignored[at] or self._is_generated_replay_placeholder(messages[at], replay_messages[at]):
                continue
            identity = host_message_identity(messages[at])
            if identity is not None:
                named[at] = identity
        # The text match passes a scaffold without finding a row for it.
        scaffolds = {at for at in named if self._is_replayed_context_scaffold_message(replay_messages[at])}
        if not self._store.chat_has_host_ids(self._session_id, self._conversation_id):
            redacting = self._config.sensitive_patterns_enabled
            adopted = [host_message_identity(messages[at], redacted=replay_messages[at] if redacting else None)
                       for at in named if at not in scaffolds]
            self._store.adopt_host_ids(self._session_id, self._conversation_id, [i for i in adopted if i is not None])
            return set()
        recorded = self._store.recorded_host_uids(
            self._session_id, self._conversation_id, [uid for uid, _digest in named.values()])
        # Text that reads like a saved image result, but whose stored row is no such image.
        shots = [messages[at] for at, (uid, digest) in named.items()
                 if messages[at].get("role") == "tool" and digest and digest not in recorded.get(uid, (digest,))
                 and any(mark in (normalize_content_value(messages[at].get("content")) or "")
                         for mark in ("[screenshot", "[audio omitted"))]
        images = self._stored_originals(shots) if shots else {}
        not_images = {id(msg) for msg in shots if id(msg) not in images}  # with redaction none is provable: keep it once
        missing = set()
        for at, (uid, digest) in named.items():
            digests = recorded.get(uid)
            if digests is None:
                missing.add(at)
                continue
            if not digest or digest in digests:
                continue
            # The host shortens stored tool results, which the text match knows.
            # Any other change under the same ID is a new version to store.
            if at in scaffolds or ("" not in digests and (
                    messages[at].get("role") != "tool" or id(messages[at]) in not_images
                    or self._says_more_than_its_reference(messages[at]))):
                shown = host_message_identity(messages[at], redacted=replay_messages[at])
                if shown is None or shown[1] not in digests:
                    missing.add(at)
        return missing

    def _rows_of_messages(self, messages, replay_messages=None, *, citing: bool = False) -> Dict[int, List[Dict[str, Any]]]:
        """For each message with a host ID, by ``id``, this chat's rows that hold it, best first.

        A row holds a message when both have the same host ID and a digest that
        proves the same content, its payload files can be read, and the message
        brings no reasoning the row lacks. A marker of output kept in a file
        has no digest; there the text comparison decides, which reads the file.
        An image result the host saved as text counts as its original. Equal
        redacted text is no proof, as the secret may have changed, so such a
        message is stored a second time; two equal rows then count as holding it,
        or every resume would add the same redacted text again.

        With ``citing``, for a summary's sources, text that reads the same under
        the same ID is enough: the message is stored, the question is where. An
        image saved as text cites nothing, since another image reads the same.
        """
        views = messages if replay_messages is None else replay_messages
        originals = {} if citing else self._stored_originals(messages)
        redacting = self._config.sensitive_patterns_enabled and not citing
        named = {}
        for msg, view in zip(messages, views):
            original = originals.get(id(msg))
            identity = host_message_identity(msg if original is None else original)
            if identity is not None:
                named[id(msg)] = (msg if original is None else original, view if original is None else original, *identity)
        if not named:
            return {}
        here = _normalize_conversation_id_value(self._conversation_id)
        recorded: dict[str, list[tuple[int, str]]] = {}
        for store_id, uid, digest, conversation in self._store.host_id_rows(
                self._session_id, sorted({entry[2] for entry in named.values()})):
            if conversation == here:
                recorded.setdefault(uid, []).append((store_id, digest))
        stored = self._store.get_batch([store_id for pairs in recorded.values() for store_id, _digest in pairs])
        found: Dict[int, List[Dict[str, Any]]] = {}
        for key, (msg, view, uid, digest) in named.items():
            ranked = []
            shown = host_message_identity(msg, redacted=view) if redacting else None
            if shown is not None and [kept for _id, kept in recorded.get(uid, ())].count(shown[1]) < 2:
                shown = None
            for store_id, kept in recorded.get(uid, ()):
                row = stored.get(store_id)
                if row is None or row["role"] != msg.get("role"):
                    continue
                proven = (digest == kept and digest[:1] not in ("", "~")) or (
                    shown is not None and shown[1] == kept and kept[:1] == "~")
                older = citing and self._config.sensitive_patterns_enabled and self._reads_like_redacted_row(view, row)
                if not older and not proven and not ((citing or digest == kept == "") and self._compaction_finds_row(view, row)):
                    continue
                if (not older and self._brings_reasoning(view, row)) or not (citing or self._stored_payloads_verified(row, msg)):
                    continue
                ranked.append((not proven, -store_id, row))
            if citing and any(not entry[0] for entry in ranked):
                # The message is exactly one of its rows, so a row that only reads like it is another version.
                ranked = [entry for entry in ranked if not entry[0]]
            if len(ranked) > 1 and citing:  # a copy whose payload file is gone comes last
                ranked = [(not self._stored_payloads_verified(entry[-1], msg), *entry) for entry in ranked]
            if ranked:
                found[key] = [entry[-1] for entry in sorted(ranked, key=lambda entry: entry[:-1])]
        return found

    def _summarized_rows_of_messages(self, messages) -> Dict[int, int]:
        """For each message with a host ID that a leaf already covers, by ``id``, the covered row.

        Any row of the message counts, and an image result saved as text counts
        as its original: a retry must not summarize what a leaf holds. A leaf
        cites no row for such a result, so between two covered messages it is
        covered with them.
        """
        rows = self._rows_of_messages(messages, citing=True)
        originals = self._stored_originals(messages)
        rows.update(self._rows_of_messages([msg for msg in messages if id(msg) in originals and id(msg) not in rows]))
        covered = self._dag.covered_message_store_ids(
            self._session_id, [row["store_id"] for held in rows.values() for row in held]) if rows else set()
        found = {key: row["store_id"] for key, held in rows.items()
                 for row in reversed(held) if row["store_id"] in covered}
        pending, before = [], None
        for msg in messages:
            if id(msg) in found:
                before = found[id(msg)]
                found.update(dict.fromkeys(pending, before))
                pending = []
            elif id(msg) in originals and before is not None:
                pending.append(id(msg))
            else:
                pending, before = [], None
        return found

    @staticmethod
    def _only_text_part(content: str) -> str:
        """The text of a stored parts list that holds one text and nothing else, otherwise ``content``.

        Covers every shape ``_active_tool_stub_content`` writes.
        """
        if not content.startswith("["):
            return content
        try:
            part = json.loads(content)
        except (ValueError, RecursionError):
            return content
        if not isinstance(part, list) or len(part) != 1:
            return content
        part = part[0]
        if isinstance(part, dict):
            if part.pop("type", None) not in ("text", "input_text", "output_text"):
                return content
            for keys in (("text", "content"), ("value", "content")):
                if not isinstance(part, dict):
                    break
                if len(part) != 1 or not any(key in part for key in keys):
                    return content
                part, = part.values()
        return part if isinstance(part, str) else content

    @staticmethod
    def _says_more_than_its_reference(msg: Dict[str, Any]) -> bool:
        """True for a tool result with text of its own around a payload marker, or after an archive pointer.

        The text match reads the file such a reference names, so it cannot see a change in that text.
        """
        text = (normalize_content_value(msg.get("content")) or "").strip()
        if extract_all_externalized_payload_refs(text) and (not is_externalized_placeholder(text) or "]" in text[:-1]):
            return True  # the placeholder pattern also spans two markers and the text between them
        _head, pointer, tail = text.rpartition("full result: ")
        return bool(pointer) and "\n" in tail

    def _is_generated_replay_placeholder(self, msg: Dict[str, Any], view: Dict[str, Any]) -> bool:
        """True for a placeholder LCM put in place of ``msg``. Quoted placeholder text is a message."""
        text = text_content_for_pattern_matching(view.get("content")) or ""
        replaced = (text_content_for_pattern_matching(msg.get("content")) or "") != text
        if self._is_volatile_ignored_quarantine_placeholder(view, text):
            return replaced or self._active_replay_placeholder_digest(text) in self._load_generated_ignored_placeholder_hashes()
        return replaced and self._is_ignored_active_replay_placeholder(view, text)

    def _brings_reasoning(self, view: Dict[str, Any], row: Dict[str, Any]) -> bool:
        """True for a reply with reasoning inside its text that the row lacks. The digest leaves reasoning out."""
        if view.get("role") != "assistant":
            return False
        # The reply's own text: a payload marker it quotes must not stand in for it.
        shown = ("assistant", normalize_content_value(view.get("content")) or "", "", "")
        return self._active_cleanup_replay_identity(shown) != shown and not self._reply_adds_nothing(view, row)

    def _reply_adds_nothing(self, msg: Dict[str, Any], row: Dict[str, Any]) -> bool:
        """True when a reply is the stored text, or that text without its reasoning."""
        said, kept = normalize_content_value(msg.get("content")) or "", row.get("content") or ""
        if said == kept:
            return True
        opened = self._message_replay_identity(row, stored_row=True, open_quoted=False)  # reads a reply kept in a payload file
        cleaned = self._active_cleanup_replay_identity(opened)
        return said == opened[1] or (cleaned is not None and said == cleaned[1])

    def _stored_originals(self, messages) -> Dict[int, Dict[str, Any]]:
        """For each message in a form only the host saves, by ``id``, a copy with the content LCM stored.

        Only one such form is accepted: a tool result with images saved as text,
        which its call ID ties to one row. Any other difference can say something
        new, a cleared or shortened result and an edited request included. All
        rows with that host ID must hold one provable version, and redacted text
        proves nothing.
        """
        if self._config.sensitive_patterns_enabled:
            return {}
        named = {}
        for msg in messages:
            content = msg.get("content")
            if msg.get("role") != "tool" or not msg.get("tool_call_id") or not isinstance(content, str) or "[" not in content:
                continue
            identity = host_message_identity(msg)
            if identity is not None and identity[1]:
                named[id(msg)] = (msg, *identity)
        if not named:
            return {}
        here = _normalize_conversation_id_value(self._conversation_id)
        uids = sorted({uid for _msg, uid, _digest in named.values()})
        versions = self._store.recorded_host_uids(self._session_id, here, uids)
        rows: dict[str, list] = {}
        for store_id, uid, digest, conversation in self._store.host_id_rows(self._session_id, uids):
            rows.setdefault(uid, []).append((store_id, digest, conversation))
        found = {}
        for key, (msg, uid, digest) in named.items():
            stored = rows.get(uid, [])
            kinds = {(kind, conversation) for _store_id, kind, conversation in stored}
            if len(kinds) != 1 or len(versions.get(uid, ())) != 1 or digest in versions[uid]:
                continue
            kind, conversation = kinds.pop()
            row = self._store.get(stored[0][0])
            if kind[:1] in ("", "~") or conversation != here or row is None or row["role"] != msg["role"]:
                continue
            original = self._original_of_saved_form(msg, row)
            # A string that looks like a list of parts has another digest than the list.
            if original is not None and host_message_identity(original) == (uid, kind):
                found[key] = original
        return found

    def _original_of_saved_form(self, msg: Dict[str, Any], row: Dict[str, Any]) -> Dict[str, Any] | None:
        """``msg`` with the content of ``row`` when it is only the host's saved form of it."""
        saved, kept = msg["content"], row.get("content")
        if not isinstance(kept, str):
            return None
        if (msg["tool_call_id"] != row.get("tool_call_id")
                or (msg.get("tool_name") or row.get("tool_name")) != row.get("tool_name")):
            return None
        if is_externalized_placeholder(kept):
            kept = self._open_replay_payload(kept, role="tool", call_id=row["tool_call_id"])
        # Different images are saved as the same text, and an older build's row has no ID to tell them apart.
        if (not kept or _host_durable_parts_text(kept) != saved
                or self._store.count_tool_result_versions(self._session_id, row["tool_call_id"]) != 1):
            return None
        return {**msg, "content": json.loads(kept)}

    def _is_own_summary(self, msg: Dict[str, Any]) -> bool:
        """True when ``msg`` is nothing but summaries of this session, exactly as LCM renders them."""
        text = msg.get("content")
        identity = host_message_identity(msg)
        if msg.get("role") != "user" or msg.get("display_kind") != "hidden" or msg.get("tool_calls") or msg.get("_absorbed_message_uids"):
            return False  # somebody quoting it, or the host merged a message into it
        if not isinstance(text, str) or (identity is not None and self._store.recorded_host_uids(
                self._session_id, self._conversation_id, [identity[0]])):
            return False
        node_ids = {int(i) for i in re.findall(r"^\[[\w -]+ Summary \(d\d+, node (\d+)\)\]$", text, re.MULTILINE)}
        nodes = [node for i in node_ids if (node := self._dag.get_node(i)) is not None and node.session_id == self._session_id]
        nodes.sort(key=lambda node: (-node.depth, node.created_at, node.node_id))  # the order LCM renders them in
        labels = {0: "Recent", 1: "Session Arc", 2: "Durable"}
        return bool(nodes) and text == "\n\n---\n\n".join(
            f"[{labels.get(node.depth, f'Depth-{node.depth}')} "
            f"Summary (d{node.depth}, node {node.node_id})]\n{node.summary}\n[Expand for details: {node.expand_hint}]"
            for node in nodes)

    def _compaction_finds_row(self, view: Dict[str, Any], row: Dict[str, Any]) -> bool:
        """True when ``view`` reads like ``row``, as the text comparison of compaction sees them."""
        text = normalize_content_value(view.get("content")) or ""
        if self._content_has_externalized_placeholder_ref(text) and (
                self._raw_externalized_placeholder_replay_identity(view) == self._raw_externalized_placeholder_replay_identity(row)):
            return True
        shown = self._message_replay_identity(view, open_quoted=False)
        kept = self._message_replay_identity(row, stored_row=True, open_quoted=False)
        if shown == kept:
            return True
        cleaned = self._active_cleanup_replay_identity(shown)
        return cleaned is not None and cleaned == self._active_cleanup_replay_identity(kept)

    def _reads_like_redacted_row(self, view: Dict[str, Any], row: Dict[str, Any]) -> bool:
        """True when ``view`` is what redaction makes of ``row``, stored before it was turned on.

        The row's own files are opened first. A file it only quotes is text.
        """
        def says(msg: Dict[str, Any]) -> tuple[str, str, str, str]:
            return (str(msg.get("role") or "unknown"), normalize_content_value(msg.get("content")) or "",
                    str(msg.get("tool_call_id") or ""), self._stable_tool_calls_identity(msg.get("tool_calls")))

        text = self._message_replay_identity(row, stored_row=True, open_quoted=False)[1]
        calls = self._restore_ingest_payload_placeholders_in_value(
            row.get("tool_calls"), session_id=str(row.get("session_id") or self._session_id or ""))
        forms: list[Any] = [text]
        if row.get("content") != text:
            forms.append(row.get("content"))  # a message that is only a quoted marker
        if not isinstance(view.get("content"), str):
            for form in list(forms):
                try:
                    forms.append(json.loads(form or ""))  # parts are redacted one by one, not as JSON text
                except (ValueError, RecursionError):
                    pass
        shown = says(view)
        for content in forms:
            kept = says(self._redact_active_replay_messages([dict(row, content=content, tool_calls=calls)])[0])
            if shown in (kept, self._active_cleanup_replay_identity(kept)):
                return True
        return False

    def _stored_payloads_verified(self, row: Dict[str, Any], msg: Dict[str, Any]) -> bool:
        """False when a stored row points at a payload file that is gone or damaged.

        A reference ``msg`` itself contains is quoted text, not where LCM put its content.
        """
        def refs(item: Dict[str, Any]) -> set[str]:
            texts = (normalize_content_value(item.get("content")) or "", json.dumps(item.get("tool_calls") or ""))
            return {ref for text in texts for ref in extract_all_externalized_payload_refs(text)}

        return all(
            verified_replay_payload(
                ref, role=row["role"], session_id=self._session_id, config=self._config, hermes_home=self._hermes_home)
            for ref in refs(row) - refs(msg)
        )

    def _reconcile_ingest_cursor_from_store(
        self, messages: List[Dict[str, Any]], *, original_messages: List[Dict[str, Any]], ignored: list[bool],
    ) -> int:
        """Infer the in-memory cursor for an existing session after process restart."""
        if not self._session_id or not messages:
            return 0

        try:
            session_count = self._store.get_session_count(self._session_id)
        except Exception as exc:  # pragma: no cover - defensive only
            logger.debug("LCM ingest cursor reconciliation count failed: %s", exc)
            return 0
        if session_count <= 0:
            placeholder_budget = self._load_generated_ignored_placeholder_hash_counts()
            placeholder_ordinals = self._load_generated_ignored_placeholder_hash_ordinals()
            if placeholder_budget and placeholder_ordinals:
                consumed: dict[str, int] = {}
                cursor = 0
                for msg in messages:
                    text = text_content_for_pattern_matching(msg.get("content")) or ""
                    digest = self._active_replay_placeholder_digest(text)
                    if not digest:
                        break
                    consumed[digest] = consumed.get(digest, 0) + 1
                    ordinal = consumed[digest]
                    remaining = int(placeholder_budget.get(digest, 0) or 0)
                    if remaining <= 0 or ordinal not in placeholder_ordinals.get(digest, set()):
                        break
                    cursor += 1
                if cursor > 0:
                    self._record_ingest_reconciliation(
                        action="advanced cursor",
                        reason="replayed generated placeholders in empty session",
                        cursor=cursor,
                        incoming=len(messages),
                        session_count=session_count,
                        stored_tail_count=0,
                        effective_incoming=cursor,
                    )
                    return cursor
            return 0

        # Prune archives are read at most once per reconciliation; never reuse
        # bytes across resumes (the host sweeps and rewrites that directory).
        self._pruned_archive_cache = {}
        self._replay_payload_cache = {}
        self._replay_payload_cache_chars = 0
        self._replay_scan_budget = _REPLAY_COPY_SCAN_BUDGET
        try:
            ordered = self._verified_ordered_replay_prefix(
                original_messages, projected_messages=messages, ignored=ignored, session_count=session_count,
            )
        finally:
            self._pruned_archive_cache = None
            self._replay_payload_cache = None
            self._replay_payload_cache_chars = 0
            self._replay_scan_budget = _REPLAY_COPY_SCAN_BUDGET
        if ordered is not None:
            ordered_cursor, scanned_rows = ordered
            self._record_ingest_reconciliation(
                action="advanced cursor",
                reason="verified ordered replay prefix",
                cursor=ordered_cursor,
                incoming=len(messages),
                session_count=session_count,
                stored_tail_count=scanned_rows,
            )
            return ordered_cursor

        tail_limit = min(max(len(messages) * 4, 64), session_count)
        stored_rows = self._store.get_session_tail(self._session_id, limit=tail_limit)
        if not stored_rows:
            return 0
        stored_tail_rows = [
            row
            for row in stored_rows
            if not self._matches_ignore_message_patterns(row, stored_row=True)
        ]
        stored_tail = [
            self._message_replay_identity(row, stored_row=True)
            for row in stored_tail_rows
        ]
        cursor = self._find_reconciled_cursor_for_store_tail(
            messages,
            stored_tail,
            stored_tail_rows=stored_tail_rows,
            allow_empty_prefix=True,
            session_count=len(stored_tail),
            raw_session_count=session_count,
        )
        if cursor is not None and cursor > 0:
            reason = (
                "skipped scaffold-only prefix"
                if not self._effective_replay_identities(messages[:cursor])
                else "replayed durable tail"
            )
            self._record_ingest_reconciliation(
                action="advanced cursor",
                reason=reason,
                cursor=cursor,
                incoming=len(messages),
                session_count=session_count,
                stored_tail_count=len(stored_tail),
                effective_incoming=len(self._effective_replay_identities(messages)),
            )
            logger.debug(
                "LCM reconciled ingest cursor after existing-session bind: session=%s cursor=%d incoming=%d stored_tail=%d session_count=%d reason=%s",
                self._session_id,
                cursor,
                len(messages),
                len(stored_tail),
                session_count,
                reason,
            )
            return cursor

        incoming_identities = self._effective_replay_identities(messages)
        stored_head_rows = self._store.get_session_messages(
            self._session_id,
            limit=tail_limit,
        )
        stored_head = [self._message_replay_identity(row, stored_row=True) for row in stored_head_rows]
        # Stale-snapshot proof uses the raw durable prefix.  Ignore-message
        # filters may suppress noisy rows for tail reconciliation, but filtered
        # history alone must not create replay evidence for skipping a batch.
        incoming_has_unproofed_raw_persisted_marker = any(
            str(msg.get("role") or "") == "tool"
            and _is_hermes_persisted_output_marker(normalize_content_value(msg.get("content")) or "")
            and recover_hermes_persisted_output_with_file_stat(
                normalize_content_value(msg.get("content")) or ""
            )
            is None
            for msg in messages
        )
        if (
            not incoming_has_unproofed_raw_persisted_marker
            and self._is_suspicious_stale_no_overlap_snapshot(
                incoming_identities,
                stored_tail,
                stored_head,
            )
        ):
            self._record_ingest_reconciliation(
                action="skipped batch",
                reason="skipped stale no-overlap snapshot",
                cursor=len(messages),
                incoming=len(messages),
                session_count=session_count,
                stored_tail_count=len(stored_tail),
                effective_incoming=len(incoming_identities),
            )
            logger.warning(
                "LCM skipped stale no-overlap snapshot after existing-session bind: session=%s incoming=%d effective_incoming=%d stored_tail=%d session_count=%d",
                self._session_id,
                len(messages),
                len(incoming_identities),
                len(stored_tail),
                session_count,
            )
            return len(messages)

        self._record_ingest_reconciliation(
            action="persisted batch",
            reason="persisted ambiguous delta",
            cursor=0,
            incoming=len(messages),
            session_count=session_count,
            stored_tail_count=len(stored_tail),
            effective_incoming=len(incoming_identities),
        )
        return 0

    def _raw_externalized_placeholder_replay_identity(self, msg: Dict[str, Any]) -> tuple[str, str, str, str]:
        return (
            str(msg.get("role") or "unknown"),
            normalize_content_value(msg.get("content")) or "",
            self._stable_tool_calls_identity(msg.get("tool_calls")),
            str(msg.get("tool_call_id") or ""),
        )

    def _without_other_messages_rows(self, messages, matched: dict[int, int]) -> dict[int, int]:
        """``matched`` without the rows that are not the message itself, for messages with a host ID.

        An ignore rule that matches a stored row drops the message mapped to it,
        so equal text is not enough there: the row needs the same host ID, and a
        reply may not bring reasoning the row lacks.
        """
        named = {id(msg): (msg, identity[0]) for msg in messages if (identity := host_message_identity(msg)) is not None}
        if not named:
            return matched
        own = {(store_id, uid) for store_id, uid, _digest, _conversation in self._store.host_id_rows(
            self._session_id, sorted({uid for _msg, uid in named.values()}))}

        def is_own(key: int, store_id: int) -> bool:
            msg, uid = named[key]
            if (store_id, uid) not in own:
                return False
            row = self._store.get(store_id) if msg.get("role") == "assistant" else None
            return msg.get("role") != "assistant" or (row is not None and self._reply_adds_nothing(msg, row))

        return {key: store_id for key, store_id in matched.items() if key not in named or is_own(key, store_id)}

    def _get_store_id_map_for_messages(self, messages: List[Dict[str, Any]]) -> dict[int, int]:
        """Map current raw message objects back to store_ids in stable order.

        Matching starts strictly after ``_last_compacted_store_id`` so repeated
        content from older already-compacted history cannot hijack the mapping.
        Synthetic summary messages simply fail to match and are skipped.  When
        active context has more occurrences of an identical replay identity than
        the store has, the surplus earliest active occurrences are treated as
        synthetic/carry-over and left unmapped so they cannot steal later stored
        literal copies with the same content.

        A message with a host ID maps to its own row wherever that is, also
        behind the frontier: a changed message is stored after its neighbours.
        What is left is matched by text. In a chat with host IDs only rows
        without one qualify there, since the others belong to another message.
        """
        own = {key: rows[0]["store_id"] for key, rows in self._rows_of_messages(messages, citing=True).items()}
        named = any(host_message_identity(msg) is not None for msg in messages)
        # A tool result whose own row reads differently has no source: call IDs
        # repeat, so an older row with its text can be another result.
        results = {id(msg): identity[0] for msg in messages if msg.get("role") == "tool" and id(msg) not in own
                   and (identity := host_message_identity(msg)) is not None}
        recorded = {uid for _id, uid, _digest, _chat in self._store.host_id_rows(
            self._session_id, sorted(set(results.values())))} if results else set()
        placed = self._rows_of_unnamed_messages(messages, messages)
        own.update({key: row["store_id"] for key, row in placed.items()})
        messages = [msg for msg in messages if id(msg) not in own and results.get(id(msg)) not in recorded]
        candidates: list[Dict[str, Any]] = []
        next_candidate_after = self._last_compacted_store_id
        while True:
            page = self._store.get_session_messages_after(
                self._session_id,
                after_store_id=next_candidate_after,
            )
            if not page:
                break
            candidates.extend(page)
            next_candidate_after = page[-1]["store_id"]
        if candidates and (named or self._store.chat_has_host_ids(self._session_id, self._conversation_id)):
            others = self._store.rows_with_host_ids(self._session_id, self._last_compacted_store_id)
            others |= set(own.values())
            candidates = [row for row in candidates if row["store_id"] not in others]
        active_identity_counts: dict[tuple[Any, ...], int] = {}
        for msg in messages:
            identity = self._message_replay_identity(msg)
            active_identity_counts[identity] = active_identity_counts.get(identity, 0) + 1
        stored_identity_counts: dict[tuple[Any, ...], int] = {}
        stored_cleanup_identity_counts: dict[tuple[Any, ...], int] = {}
        # Capture each candidate's identity (and its cleanup variant) here - both
        # are already computed for the counts below, so this adds no work. The
        # match-probe loops reuse them instead of recomputing
        # _message_replay_identity(stored_row=True) for every (message, probe)
        # pair. That call is expensive when a stored row carries an externalized
        # payload (JSON canonicalization + a payload-file read), so eliminating
        # the O(candidates^2) recomputes removes repeated disk reads on
        # tool-output-heavy histories. Raw-placeholder identities stay lazy (see
        # the memo below) since most rows never need them.
        stored_identities: list[tuple[Any, ...]] = []
        stored_cleanup_identities: list[Optional[tuple[Any, ...]]] = []
        for stored in candidates:
            identity = self._message_replay_identity(stored, stored_row=True)
            stored_identities.append(identity)
            cleanup_identity = self._active_cleanup_replay_identity(identity)
            stored_cleanup_identities.append(cleanup_identity)
            stored_identity_counts[identity] = stored_identity_counts.get(identity, 0) + 1
            if cleanup_identity is not None:
                stored_cleanup_identity_counts[cleanup_identity] = (
                    stored_cleanup_identity_counts.get(cleanup_identity, 0) + 1
                )

        # Lazily memoize raw-placeholder identities: only the placeholder-ref
        # paths need them, and most histories have few (or none), so computing
        # them on demand keeps the common case free.
        _raw_placeholder_identity_cache: dict[int, tuple[str, str, str, str]] = {}

        def stored_raw_placeholder_identity(probe_idx: int) -> tuple[str, str, str, str]:
            cached = _raw_placeholder_identity_cache.get(probe_idx)
            if cached is None:
                cached = self._raw_externalized_placeholder_replay_identity(candidates[probe_idx])
                _raw_placeholder_identity_cache[probe_idx] = cached
            return cached
        active_surplus_skips: dict[tuple[Any, ...], int] = {}
        generated_surplus_skip_message_ids: set[int] = set()
        generated_placeholder_message_ids = getattr(
            self,
            "_generated_ignored_active_replay_placeholder_message_ids",
            set(),
        )
        for identity, active_count in active_identity_counts.items():
            wanted_cleanup_identity = self._active_cleanup_replay_identity(identity)
            stored_exact = stored_identity_counts.get(identity, 0)
            stored_cleanup = 0
            if wanted_cleanup_identity is not None:
                stored_cleanup = stored_cleanup_identity_counts.get(wanted_cleanup_identity, 0)
            stored_available = max(stored_exact, stored_cleanup)
            if active_count > stored_available:
                surplus_count = active_count - stored_available
                for msg in messages:
                    if surplus_count <= 0:
                        break
                    if id(msg) not in generated_placeholder_message_ids:
                        continue
                    if self._message_replay_identity(msg) != identity:
                        continue
                    generated_surplus_skip_message_ids.add(id(msg))
                    surplus_count -= 1
                if surplus_count > 0:
                    active_surplus_skips[identity] = surplus_count

        placeholder_identity_counts: dict[tuple[str, str, str, str], int] = {}
        for msg in messages:
            msg_content = normalize_content_value(msg.get("content")) or ""
            if msg.get("store_id") is None and self._content_has_externalized_placeholder_ref(msg_content):
                raw_identity = self._raw_externalized_placeholder_replay_identity(msg)
                placeholder_identity_counts[raw_identity] = placeholder_identity_counts.get(raw_identity, 0) + 1
        self._current_compress_placeholder_identity_counts = placeholder_identity_counts

        def find_raw_placeholder_match_index(
            raw_identity: tuple[str, str, str, str],
            start_idx: int,
        ) -> int | None:
            probe_idx = start_idx
            while probe_idx < len(candidates):
                if stored_raw_placeholder_identity(probe_idx) == raw_identity:
                    return probe_idx
                probe_idx += 1
            return None

        def find_message_match_index(msg: Dict[str, Any], start_idx: int) -> int | None:
            msg_content = normalize_content_value(msg.get("content")) or ""
            if msg.get("store_id") is None and self._content_has_externalized_placeholder_ref(msg_content):
                raw_identity = self._raw_externalized_placeholder_replay_identity(msg)
                raw_match_idx = find_raw_placeholder_match_index(raw_identity, start_idx)
                if raw_match_idx is not None:
                    return raw_match_idx

            message_identity = self._message_replay_identity(msg)
            wanted_cleanup_identity = self._active_cleanup_replay_identity(message_identity)
            probe_idx = start_idx
            while probe_idx < len(candidates):
                stored_identity = stored_identities[probe_idx]
                if stored_identity == message_identity:
                    return probe_idx
                if (
                    wanted_cleanup_identity is not None
                    and stored_cleanup_identities[probe_idx] == wanted_cleanup_identity
                ):
                    return probe_idx
                probe_idx += 1
            return None

        def matched_remaining_message_ids(
            message_start_idx: int,
            start_store_idx: int,
            surplus_skips: dict[tuple[Any, ...], int],
        ) -> set[int]:
            matched_message_ids: set[int] = set()
            local_surplus_skips = dict(surplus_skips)
            probe_idx = start_store_idx
            for remaining_msg in messages[message_start_idx:]:
                msg_content = normalize_content_value(remaining_msg.get("content")) or ""
                if (
                    remaining_msg.get("store_id") is None
                    and self._content_has_externalized_placeholder_ref(msg_content)
                ):
                    raw_identity = self._raw_externalized_placeholder_replay_identity(remaining_msg)
                    raw_match_idx = find_raw_placeholder_match_index(raw_identity, probe_idx)
                    if raw_match_idx is not None:
                        matched_message_ids.add(id(remaining_msg))
                        probe_idx = raw_match_idx + 1
                        continue
                message_identity = self._message_replay_identity(remaining_msg)
                if id(remaining_msg) in generated_surplus_skip_message_ids:
                    continue
                surplus = local_surplus_skips.get(message_identity, 0)
                if surplus > 0:
                    local_surplus_skips[message_identity] = surplus - 1
                    continue
                match_idx = find_message_match_index(remaining_msg, probe_idx)
                if match_idx is None:
                    continue
                matched_message_ids.add(id(remaining_msg))
                probe_idx = match_idx + 1
            return matched_message_ids

        ids_by_message_id: dict[int, int] = dict(own)
        store_idx = 0
        for msg_idx, msg in enumerate(messages):
            msg_content = normalize_content_value(msg.get("content")) or ""
            if msg.get("store_id") is None and self._content_has_externalized_placeholder_ref(msg_content):
                raw_identity = self._raw_externalized_placeholder_replay_identity(msg)
                if placeholder_identity_counts.get(raw_identity, 0) > 1:
                    match_idx = find_raw_placeholder_match_index(raw_identity, store_idx)
                    if match_idx is not None:
                        ids_by_message_id[id(msg)] = candidates[match_idx]["store_id"]
                        store_idx = match_idx + 1
                else:
                    # Prefer a later duplicate only when it does not orphan
                    # later active messages that still need monotonic mapping.
                    first_match_idx = find_raw_placeholder_match_index(raw_identity, store_idx)
                    if first_match_idx is not None:
                        baseline_suffix_ids = matched_remaining_message_ids(
                            msg_idx + 1,
                            first_match_idx + 1,
                            active_surplus_skips,
                        )
                    else:
                        baseline_suffix_ids = set()
                    probe_idx = len(candidates) - 1
                    while first_match_idx is not None and probe_idx >= first_match_idx:
                        stored = candidates[probe_idx]
                        if stored_raw_placeholder_identity(probe_idx) == raw_identity:
                            candidate_suffix_ids = matched_remaining_message_ids(
                                msg_idx + 1,
                                probe_idx + 1,
                                active_surplus_skips,
                            )
                            if not baseline_suffix_ids.issubset(candidate_suffix_ids):
                                probe_idx -= 1
                                continue
                            ids_by_message_id[id(msg)] = stored["store_id"]
                            store_idx = probe_idx + 1
                            break
                        probe_idx -= 1
                if id(msg) in ids_by_message_id:
                    continue
            message_identity = self._message_replay_identity(msg)
            if id(msg) in generated_surplus_skip_message_ids:
                continue
            surplus = active_surplus_skips.get(message_identity, 0)
            if surplus > 0:
                active_surplus_skips[message_identity] = surplus - 1
                continue
            match_idx = find_message_match_index(msg, store_idx)
            if match_idx is not None:
                ids_by_message_id[id(msg)] = candidates[match_idx]["store_id"]
                store_idx = match_idx + 1

        return ids_by_message_id
