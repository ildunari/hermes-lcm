"""Leaf-compaction pipeline for the LCM engine (WS5 Seam 6).

The ``CompactionMixin`` holds the compaction gate + pipeline: ``should_compress``
/ ``should_compress_preflight`` (public), the leaf-candidate and chunk-selection
helpers, and the main ``compress`` entry point. These methods were lifted
verbatim out of ``LCMEngine`` and continue to run bound to the engine instance
(``self`` is the ``LCMEngine``), so they read and write the engine's runtime
state (``_ingest_cursor``, ``_store``, ``_dag``, ``_lifecycle``, status/telemetry
fields, per-turn caches) and call back into engine helpers (ingest,
reconciliation, placeholder-ledger, the summarize-with-rescue step, assembly,
lifecycle) through normal attribute lookup. ``LCMEngine`` mixes this in ahead of
``ContextEngine`` so the mixin's ``compress`` / ``should_compress`` /
``should_compress_preflight`` override the ContextEngine protocol defaults.
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from concurrent.futures import CancelledError, wait as wait_for_futures
from typing import Any, Dict, List, Optional, Tuple
import hashlib
import json

from .config import hermes_compression_route_is_openai_codex
from .dag import SummaryNode
from .escalation import (
    SummaryDeadlineExhausted,
    SummaryRescueBudgetExhausted,
    SummaryRoutesUnavailable,
)
from .message_analysis import _tool_call_id
from .message_content import text_content_for_pattern_matching
from .oversized_turn import (
    GUARD_REASON_NO_BUDGET,
    OVERSIZED_TURN_MIN_MARGIN_TOKENS,
    OversizedTurnError,
    find_oversized_newest_turn,
    oversized_turn_guard_state,
)
from .sanitize import _contains_sensitive_redaction
from .sweep_prefetch import LeafSummaryPrefetcher
from .tokens import (
    active_tokenizer_name,
    count_message_tokens,
    count_messages_tokens,
    count_tokens,
)

logger = logging.getLogger(__name__)

# Defaults; the live values come from LCMConfig.threshold_full_sweep_*.
_THRESHOLD_FULL_SWEEP_MAX_PASSES = 12
_THRESHOLD_FULL_SWEEP_MAX_SECONDS = 120.0
# Seconds a sweep keeps waiting on a prefetched summary past its deadline:
# each call is already capped to the deadline, this only absorbs transport.
_PREFETCH_RESULT_GRACE_SECONDS = 5.0
# Planning-only estimate of a leaf summary's size relative to its source, used
# to stop prefetching once planned chunks already reach the active target.
_PREFETCH_SUMMARY_RATIO_ESTIMATE = 0.15


# A sweep that stopped for one of these reasons is not followed by another
# sweep in the same session within its wall-time window.
_SWEEP_WINDOW_STOP_REASONS = frozenset({
    "pass_budget_exhausted",
    "time_budget_exhausted",
    "summary_routes_unavailable",
    "sweep_window_exhausted",
})

# After a sweep stops for one of those reasons the skip stays active for at
# least this long (capped at the sweep budget), even once the window deadline
# has passed: a pass that ran into its deadline returns at or after it, and
# Hermes' next preflight pass follows within milliseconds.
_SWEEP_STOP_COOLDOWN_SECONDS = 30.0

# Host compaction triggers that run below threshold on an idle session.
# Hermes: agent/turn_context_compaction.py and gateway/run_watchers_idle.py
# ("idle"), agent/prompt_cache_lifecycle/edge.py ("cache_expiry").
_IDLE_COMPACTION_TRIGGERS = frozenset({"idle", "cache_expiry"})


class _SweepPassBudgetExhausted(Exception):
    """Internal: a sweep's started-call budget is used up mid-pass."""


def _sweep_setting(config: Any, name: str, default: Any, cast: Any) -> Any:
    try:
        value = cast(getattr(config, name, default))
    except (TypeError, ValueError, OverflowError):
        return default
    if cast is float and not math.isfinite(value):
        # ``inf`` would disable the sweep deadline; ``nan`` clamps to zero.
        return default
    return value


def compress_boundary_fingerprint(messages: List[Dict[str, Any]]) -> Optional[str]:
    """Digest of a whole message list, used to recognise compress()'s exact input."""
    try:
        payload = json.dumps(messages, sort_keys=True, default=str, ensure_ascii=False)
    except Exception:  # pragma: no cover - defensive only
        return None
    return hashlib.sha256(payload.encode("utf-8", "surrogatepass")).hexdigest()


class CompactionMixin:
    def _maybe_reclassify_late_auxiliary_before_compaction_write(self) -> None:
        maybe_reclassify = getattr(
            self,
            "_maybe_reclassify_current_session_as_auxiliary_before_message_ingest",
            None,
        )
        if callable(maybe_reclassify):
            maybe_reclassify()

    def should_compress(self, prompt_tokens: int = None) -> bool:
        if self._bypasses_lcm_context_management():
            auxiliary_session_id = self._thread_context_session_id()
            if auxiliary_session_id:
                self._auxiliary_checkpoint(auxiliary_session_id, estimate=prompt_tokens)
            elif self._native_checkpoint_active:
                self._host_tokens_for_preflight = prompt_tokens
            if prompt_tokens is None and self.awaiting_real_usage_after_compression:
                return False
            if self._compression_boundary_cooldown_active():
                return False
            if prompt_tokens is not None:
                tokens = prompt_tokens
            elif auxiliary_session_id:
                tokens = self._current_auxiliary_prompt_tokens(auxiliary_session_id)
            else:
                tokens = self.last_prompt_tokens
            if self._should_force_overflow_recovery(observed_tokens=tokens):
                return True
            if self.threshold_tokens <= 0:
                return False
            return tokens >= self.threshold_tokens
        self._oversized_turn_only_request = False
        self._host_tokens_for_preflight = None
        if prompt_tokens is None and self.awaiting_real_usage_after_compression:
            return False
        if self._compression_boundary_cooldown_active():
            wants = self._oversized_turn_admission_request(prompt_tokens)
        else:
            tokens = prompt_tokens if prompt_tokens is not None else self.last_prompt_tokens
            wants = self._should_force_overflow_recovery(observed_tokens=tokens) or (
                self.threshold_tokens > 0 and tokens >= self.threshold_tokens
            )
        if not wants and prompt_tokens is not None and prompt_tokens > 0:
            # Hermes' turn-start pass calls should_compress(figure) and, only
            # when that says no, should_compress_preflight(messages) on the
            # list it measured. Keep the figure for that hook so its
            # oversized-turn probe sees the host's system prompt and tool
            # schemas. compress() and a provider response discard it.
            self._host_tokens_for_preflight = int(prompt_tokens)
        return wants

    def should_compress_preflight(self, messages):
        """Pre-flight check — also ingests messages into the store."""
        sid = self._thread_context_session_id()
        if sid:
            estimate = self._auxiliary_checkpoint(sid, estimate=None).estimate
            self._remember_lcm_bypass_message_prefix(sid, messages)
            if self._below_native_replay_limit(messages, estimate):
                return False
            return self._bypass_preflight_pressure(messages)
        self._discard_session_end_handoff()
        self._oversized_turn_only_request = False
        host_tokens = getattr(self, "_host_tokens_for_preflight", None)
        self._host_tokens_for_preflight = None
        native_replay = self._below_native_replay_limit(messages, host_tokens)
        wants_compress = self._should_compress_preflight(messages, native_replay=native_replay)
        if not wants_compress and self._preflight_sees_oversized_newest_turn(
            messages, host_tokens
        ):
            # compress() is where the split-input error is raised; the host
            # swallows exceptions from this hook, so ask it to call compress().
            # This runs even during a boundary cooldown: the refusal produces
            # no summary, and the cooldown exists only to hold back summary
            # work. The request is an admission pass: should compress() find
            # the turn fits after all, it runs no summary.
            self._preflight_cleanup_only = False
            self._oversized_turn_only_request = True
            wants_compress = True
        if not wants_compress:
            return False
        self._arm_session_end_preflight(messages)
        return True

    def _below_native_replay_limit(self, messages, host_tokens):
        return (
            host_tokens is not None and 0 < host_tokens < self.threshold_tokens
            and self._has_native_replay(messages)
            and not self._should_force_overflow_recovery(observed_tokens=host_tokens)
        )

    def _bypass_preflight_pressure(self, messages):
        if self._compression_boundary_cooldown_active():
            return False
        rough = count_messages_tokens(messages)
        return self._should_force_overflow_recovery(observed_tokens=rough, messages=messages) or (
            self.threshold_tokens > 0 and rough >= self.threshold_tokens
        )

    def _should_compress_preflight(self, messages, *, native_replay=False):
        self._preflight_cleanup_only = False
        self._maybe_reclassify_late_auxiliary_before_compaction_write()
        if self._bypasses_lcm_context_management():
            self._remember_lcm_bypass_message_prefix(self._bypass_lcm_session_id(), messages)
            return not native_replay and self._bypass_preflight_pressure(messages)
        rough = count_messages_tokens(messages)
        pre_ingest_placeholder_ambiguous_noop = False
        pre_ingest_noop_reason = ""
        if (
            self.threshold_tokens > 0
            and rough >= self.threshold_tokens
            and not self._compiled_ignore_message_patterns
            and any(
                self._is_ignored_active_replay_placeholder(
                    msg,
                    text_content_for_pattern_matching(msg.get("content")) or "",
                )
                for msg in messages
            )
        ):
            eligible, reason = self._leaf_compaction_candidate_status(
                messages,
                allow_partial_leaf=self._config.threshold_full_sweep_enabled,
            )
            pre_ingest_placeholder_ambiguous_noop = not eligible
            pre_ingest_noop_reason = reason
        replay_messages = None
        if self._session_id and messages:
            try:
                replay_messages = self._ingest_messages(messages)
                self._record_ingest_success()
            except Exception as e:
                # Fail closed for NORMAL threshold compaction: the store did not
                # accept this turn, so do not compact against a store missing the
                # latest messages - that could rebuild active context without
                # them. But still honor emergency overflow recovery, whose whole
                # job is to keep the prompt under the provider limit; it converges
                # via deterministic L3 truncation without needing the store write.
                self._record_ingest_failure("preflight", e)
                if native_replay:
                    return False
                if self._should_force_overflow_recovery(observed_tokens=rough):
                    return True
                return False
        if native_replay:
            # The host priced the checkpointed request below threshold.
            # Keep indexing the full prefix, but do not summarize it again or
            # treat its durable size as overflow. Preserve deterministic
            # cleanup and the split-input guard via the admission-only path.
            if replay_messages is not None and self._replay_diff_requests_ingest_cleanup(
                messages, replay_messages
            ):
                # A cached post-turn view was previously marked sent. This
                # preflight is adopting it for a new request, so the cleanup
                # pass must stay admission-only even for that cache hit.
                self._active_replay_view_pending_send = True
                self._oversized_turn_only_request = True
                return self._mark_preflight_compression_requested()
            return False
        if replay_messages is not None and replay_messages != messages:
            replay_rough = count_messages_tokens(replay_messages)
            cleanup_requested = self._replay_diff_requests_ingest_cleanup(
                messages,
                replay_messages,
            )
            force_overflow_requested = self._should_force_overflow_recovery(
                observed_tokens=rough,
                messages=messages,
            ) or self._should_force_overflow_recovery(
                observed_tokens=replay_rough,
                messages=replay_messages,
            )
            if cleanup_requested:
                # The host reaches this hook only after its normal automatic
                # threshold path declined to compact. Adopt deterministic
                # replay cleanup (for example a newly externalized tool-result
                # stub), but do not let that maintenance call piggyback a leaf
                # summary hundreds of thousands of tokens before the configured
                # threshold. At/over threshold the host calls compress()
                # directly, without this preflight-only flag.
                # Sub-threshold deferred maintenance is the exception: the same
                # history without a replay diff would already request it below,
                # so a deterministic cleanup (for example a sensitive-redaction
                # marker) must not suppress that already-due compaction.
                if not force_overflow_requested:
                    if self._compression_boundary_cooldown_active():
                        self._preflight_cleanup_only = True
                    elif (
                        self.threshold_tokens <= 0
                        or max(rough, replay_rough) < self.threshold_tokens
                    ):
                        self._refresh_raw_backlog_debt(
                            replay_messages,
                            observed_tokens=replay_rough,
                        )
                        if not self._should_run_deferred_maintenance(
                            replay_messages,
                            observed_tokens=replay_rough,
                        ):
                            self._preflight_cleanup_only = True
                return self._mark_preflight_compression_requested()
            if force_overflow_requested:
                return self._mark_preflight_compression_requested()
            # A boundary skip cools down summary-producing leaf/condensation
            # work. It must not prevent the host from adopting a replay cleanup
            # that ingest has already made durable (for example a live tool
            # result stub); those returns above are deterministic and add no
            # summarizer spend.
            if self._compression_boundary_cooldown_active():
                return False
            if pre_ingest_placeholder_ambiguous_noop:
                self._last_compression_status = "noop"
                self._last_compression_noop_reason = pre_ingest_noop_reason
                logger.info("LCM preflight compression no-op: %s", pre_ingest_noop_reason)
                return False
            # A replay diff alone (without a deterministic cleanup above) must
            # not let summary-producing leaf compaction run below the configured
            # threshold: the host reaches this hook only after its own threshold
            # path declined, so requesting leaf work here would summarize far
            # below ``threshold_tokens``. Mirror the no-diff branch below.
            replay_over_threshold = (
                self.threshold_tokens > 0 and replay_rough >= self.threshold_tokens
            )
            if (
                self.threshold_tokens <= 0
                or replay_over_threshold
                or not self._config.enforce_compaction_threshold
            ):
                eligible, reason = self._leaf_compaction_candidate_status(
                    replay_messages,
                    allow_partial_leaf=bool(
                        self._config.threshold_full_sweep_enabled
                        and replay_over_threshold
                    ),
                )
                if eligible:
                    return self._mark_preflight_compression_requested()
            if self._has_ignored_backlog_outside_fresh_tail(replay_messages):
                return self._mark_preflight_compression_requested()
            if replay_over_threshold:
                if self._should_run_deferred_maintenance(replay_messages, observed_tokens=replay_rough):
                    return self._mark_preflight_compression_requested()
                self._last_compression_status = "noop"
                self._last_compression_noop_reason = reason
                logger.info("LCM preflight compression no-op: %s", reason)
                return False
            self._refresh_raw_backlog_debt(replay_messages, observed_tokens=replay_rough)
            if self._should_run_deferred_maintenance(replay_messages, observed_tokens=replay_rough):
                return self._mark_preflight_compression_requested()
            return False
        if self._compression_boundary_cooldown_active():
            return False
        if self._should_force_overflow_recovery(observed_tokens=rough):
            return self._mark_preflight_compression_requested()
        if self.threshold_tokens > 0 and rough >= self.threshold_tokens:
            if pre_ingest_placeholder_ambiguous_noop:
                self._last_compression_status = "noop"
                self._last_compression_noop_reason = pre_ingest_noop_reason
                logger.info("LCM preflight compression no-op: %s", pre_ingest_noop_reason)
                return False
            eligible, reason = self._leaf_compaction_candidate_status(
                messages,
                allow_partial_leaf=self._config.threshold_full_sweep_enabled,
            )
            if eligible:
                return self._mark_preflight_compression_requested()
            if self._has_ignored_backlog_outside_fresh_tail(messages):
                return self._mark_preflight_compression_requested()
            if self._should_run_deferred_maintenance(messages, observed_tokens=rough):
                return self._mark_preflight_compression_requested()
            self._last_compression_status = "noop"
            self._last_compression_noop_reason = reason
            logger.info("LCM preflight compression no-op: %s", reason)
            return False
        self._refresh_raw_backlog_debt(messages, observed_tokens=rough)
        if self._should_run_deferred_maintenance(messages, observed_tokens=rough):
            return self._mark_preflight_compression_requested()
        return False

    def _replay_diff_requests_ingest_cleanup(
        self,
        original_messages: List[Dict[str, Any]],
        replay_messages: List[Dict[str, Any]],
    ) -> bool:
        if len(original_messages) != len(replay_messages):
            return True
        for original_msg, replay_msg in zip(original_messages, replay_messages):
            original_text = text_content_for_pattern_matching(original_msg.get("content")) or ""
            replay_text = text_content_for_pattern_matching(replay_msg.get("content")) or ""
            if original_text != replay_text:
                if replay_text.startswith("[Externalized LCM ingest payload:"):
                    return True
                if replay_text.startswith("[Externalized payload: kind=raw_payload;"):
                    return True
                if replay_text.startswith("[Externalized tool output:"):
                    return True
                if replay_text.startswith("[LCM active replay placeholder: assistant output quarantined;"):
                    return True
                if replay_text.startswith("[LCM active replay placeholder: message ignored;"):
                    return True
                if "[LCM sensitive redaction:" in replay_text:
                    return True
            if original_msg.get("content") != replay_msg.get("content") and _contains_sensitive_redaction(
                replay_msg.get("content")
            ):
                return True
            if original_msg.get("tool_calls") != replay_msg.get("tool_calls") and _contains_sensitive_redaction(
                replay_msg.get("tool_calls")
            ):
                return True
        return False

    def _has_ignored_backlog_outside_fresh_tail(self, messages: List[Dict[str, Any]]) -> bool:
        if not self._compiled_ignore_message_patterns or not messages:
            return False
        fresh_tail_start = self._fresh_tail_start(messages)
        leading_anchor_count = self._leading_anchor_count(messages)
        if fresh_tail_start <= leading_anchor_count:
            return False
        previous_store_id_map = self._current_compress_store_ids_by_message_id
        self._current_compress_store_ids_by_message_id = self._get_store_id_map_for_messages(
            messages[leading_anchor_count:fresh_tail_start]
        )
        try:
            return any(
                self._matches_ignore_message_patterns(msg)
                or self._mapped_stored_row_matches_ignore_message_patterns(msg)
                for msg in messages[leading_anchor_count:fresh_tail_start]
            )
        finally:
            self._current_compress_store_ids_by_message_id = previous_store_id_map

    def _leaf_compaction_candidate_status(
        self,
        messages: List[Dict[str, Any]],
        *,
        force_overflow: bool = False,
        allow_partial_leaf: bool = False,
    ) -> tuple[bool, str]:
        """Return whether a normal leaf compaction pass can actually run.

        The host asks ``should_compress_preflight`` before it emits user-visible
        compression status. A session can be over the global context threshold
        while all pressure sits in the protected fresh tail, or while the raw
        backlog outside that tail is still smaller than the configured leaf
        chunk. In that case ``compress()`` would immediately no-op, so preflight
        should not advertise a compaction attempt yet.
        """
        if not messages:
            return False, "empty message list"
        fresh_tail_start = self._fresh_tail_start(messages)
        leading_anchor_count = self._leading_anchor_count(messages)
        if fresh_tail_start <= leading_anchor_count:
            return False, "no eligible raw backlog outside fresh tail"

        candidate_raw = messages[leading_anchor_count:fresh_tail_start]
        if not candidate_raw:
            return False, "no eligible raw backlog outside fresh tail"
        generated_placeholder_hashes = self._load_generated_ignored_placeholder_hashes()
        if self._compiled_ignore_message_patterns or generated_placeholder_hashes:
            previous_store_id_map = self._current_compress_store_ids_by_message_id
            self._current_compress_store_ids_by_message_id = self._get_store_id_map_for_messages(candidate_raw)
            try:
                filtered_candidate_raw: list[Dict[str, Any]] = []
                for msg in candidate_raw:
                    content_text = text_content_for_pattern_matching(msg.get("content")) or ""
                    volatile_digest = self._active_replay_placeholder_digest(content_text)
                    generated_volatile_placeholder = (
                        self._is_volatile_ignored_quarantine_placeholder(msg, content_text)
                        and volatile_digest is not None
                        and volatile_digest in generated_placeholder_hashes
                    )
                    if (
                        self._matches_ignore_message_patterns(msg)
                        or self._mapped_stored_row_matches_ignore_message_patterns(msg)
                        or self._is_ignored_active_replay_placeholder(msg, content_text)
                        or generated_volatile_placeholder
                    ):
                        continue
                    filtered_candidate_raw.append(msg)
            finally:
                self._current_compress_store_ids_by_message_id = previous_store_id_map
            candidate_raw = filtered_candidate_raw
            if not candidate_raw:
                return False, "no eligible raw backlog outside fresh tail"

        if force_overflow:
            return True, "forced overflow recovery"

        raw_tokens_outside_tail = count_messages_tokens(candidate_raw)
        if allow_partial_leaf:
            return True, "eligible partial threshold-sweep leaf"
        if self._config.dynamic_leaf_chunk_enabled:
            working_leaf_chunk_tokens = self._working_leaf_chunk_tokens(raw_tokens_outside_tail)
        else:
            working_leaf_chunk_tokens = self._config.leaf_chunk_tokens
        if raw_tokens_outside_tail < working_leaf_chunk_tokens:
            return False, "raw backlog outside fresh tail is below leaf chunk threshold"
        return True, "eligible raw backlog outside fresh tail"

    def _working_leaf_chunk_tokens(self, raw_tokens_outside_tail: int) -> int:
        base = max(1, self._config.leaf_chunk_tokens)
        if not self._config.dynamic_leaf_chunk_enabled:
            return base
        ceiling = max(base, self._config.dynamic_leaf_chunk_max)
        working = base
        while working < ceiling and raw_tokens_outside_tail > working * 2:
            working = min(ceiling, working * 2)
        return working

    def _select_oldest_leaf_chunk(
        self,
        candidate_raw: List[Dict[str, Any]],
        working_leaf_chunk_tokens: int,
    ) -> List[Dict[str, Any]]:
        selected: list[Dict[str, Any]] = []
        used = 0
        for msg in candidate_raw:
            msg_tokens = count_message_tokens(msg)
            if used + msg_tokens > working_leaf_chunk_tokens and selected:
                break
            selected.append(msg)
            used += msg_tokens

        # A token boundary must not bisect an assistant/tool-result group. The
        # fresh-tail resolver protects the other side of the compaction window;
        # this protects boundaries between successive leaf passes.
        pending_tool_call_ids: set[str] = set()
        for msg in selected:
            role = str(msg.get("role") or "")
            if role == "assistant":
                pending_tool_call_ids = {
                    call_id
                    for call_id in (
                        _tool_call_id(tool_call)
                        for tool_call in (msg.get("tool_calls") or [])
                    )
                    if call_id
                }
            elif role == "tool" and pending_tool_call_ids:
                pending_tool_call_ids.discard(str(msg.get("tool_call_id") or ""))
            elif role in {"user", "system"}:
                pending_tool_call_ids.clear()

        if pending_tool_call_ids:
            for msg in candidate_raw[len(selected):]:
                if str(msg.get("role") or "") != "tool":
                    break
                result_id = str(msg.get("tool_call_id") or "")
                if result_id not in pending_tool_call_ids:
                    break
                selected.append(msg)
                pending_tool_call_ids.discard(result_id)
                if not pending_tool_call_ids:
                    break
        return selected

    # Covered-prefix lookups run in batches so a long prefix costs a few
    # indexed queries rather than one query per message.
    _COVERED_PREFIX_BATCH = 256
    # Older pages fetched while looking for the first unmapped message's row.
    _COVERED_PREFIX_MAX_EXTRA_PAGES = 8

    def _already_compacted_raw_prefix_len(self, candidate_raw: List[Dict[str, Any]]) -> int:
        """Count leading ``candidate_raw`` messages an earlier leaf already covers.

        A sweep commits every leaf pass at once, while the host only rewrites
        its transcript when compress() returns. After an abort (``/stop``, a
        commit-fence refusal, a crash) the host retries with raw messages
        whose rows are already summarized. Those messages either map to rows
        at or before the frontier (so the store-id map, which starts after
        the frontier, cannot see them) or, when the frontier write was lost,
        to rows that an existing ``messages`` leaf already lists. Either way
        they are represented by the DAG and must not be summarized again.

        The whole prefix is examined, in batches: an abort after hundreds of
        compacted messages must not leave a remainder that is re-summarized
        and then discarded for lack of lineage on every later turn.
        """
        self._covered_prefix_store_ids = []
        session_id = self._session_id
        if not session_id or not candidate_raw:
            return 0
        store_map = getattr(self, "_current_compress_store_ids_by_message_id", None) or {}
        frontier = int(self._last_compacted_store_id or 0)
        in_chat = set(store_map.values())
        try:
            # A message with a host ID is covered when a leaf lists any of its rows.
            store_map = {**store_map, **self._summarized_rows_of_messages(candidate_raw)}
        except Exception:
            logger.debug("LCM covered-row lookup by host ID failed", exc_info=True)
        leading_unmapped = 0
        for msg in candidate_raw:
            if id(msg) in store_map:
                break
            leading_unmapped += 1
        if leading_unmapped and frontier <= 0:
            return 0
        try:
            count = 0
            covered_ids: List[int] = []
            if leading_unmapped:
                count = self._covered_unmapped_prefix_len(
                    session_id, candidate_raw[:leading_unmapped], frontier, covered_ids,
                )
                if count < leading_unmapped:
                    self._covered_prefix_store_ids = covered_ids
                    return count
            batch_size = self._COVERED_PREFIX_BATCH
            while count < len(candidate_raw):
                batch_ids: List[int] = []
                for msg in candidate_raw[count:count + batch_size]:
                    store_id = store_map.get(id(msg))
                    if store_id is None:
                        break
                    batch_ids.append(store_id)
                if not batch_ids:
                    break
                if count == 0 and not self._dag.covered_message_store_ids(
                    session_id, batch_ids[:1]
                ):
                    # Common case: one indexed probe of the oldest row first.
                    break
                covered = self._dag.covered_message_store_ids(session_id, batch_ids)
                matched = 0
                for store_id in batch_ids:
                    if store_id not in covered:
                        break
                    covered_ids.append(store_id)
                    matched += 1
                count += matched
                if matched < batch_size:
                    break
        except Exception:
            logger.debug("LCM covered-prefix lookup failed", exc_info=True)
            return 0
        self._covered_prefix_store_ids = covered_ids
        if count:
            newest_covered = max(
                (store_map[id(msg)] for msg in candidate_raw[:count] if id(msg) in store_map),
                default=0,
            )
            # Stay below the row of every message that is still raw.
            own = {getattr(self, "_current_compress_store_ids_by_message_id", {}).get(id(msg)) for msg in candidate_raw[:count]}
            still_raw = [store_id for store_id in in_chat - own if store_id > frontier]
            newest_covered = min([newest_covered, *(store_id - 1 for store_id in still_raw)])
            if newest_covered > int(self._last_compacted_store_id or 0):
                # The leaf was published but its frontier write was lost.
                self._last_compacted_store_id = newest_covered
                self._persist_frontier_marker()
        return count

    def _covered_unmapped_prefix_len(
        self,
        session_id: str,
        unmapped: List[Dict[str, Any]],
        frontier: int,
        covered_ids: Optional[List[int]] = None,
    ) -> int:
        """How many of ``unmapped`` (no store-id mapping) match covered rows <= frontier.

        Rows are read newest-first through the frontier, enough for every
        unmapped message plus slack for stored rows the host no longer
        replays; older pages are added only while the first message's row is
        not yet in view. Messages are then matched to rows in order.
        """
        identities = [self._message_replay_identity(msg) for msg in unmapped]
        cleanup = [self._active_cleanup_replay_identity(identity) for identity in identities]

        def row_identity(row: Dict[str, Any]) -> Any:
            return self._message_replay_identity(row, stored_row=True)

        def matches(index: int, ident: Any) -> bool:
            return ident == identities[index] or (
                cleanup[index] is not None
                and self._active_cleanup_replay_identity(ident) == cleanup[index]
            )

        page = len(unmapped) + 64
        rows = self._store.get_session_messages_through(session_id, frontier, limit=page)
        row_ids: List[Any] = [None] * len(rows)

        def identity_at(position: int) -> Any:
            if row_ids[position] is None:
                row_ids[position] = row_identity(rows[position])
            return row_ids[position]

        last_page_full = len(rows) >= page
        extra_pages = 0
        while (
            rows
            and last_page_full
            and extra_pages < self._COVERED_PREFIX_MAX_EXTRA_PAGES
            and not any(matches(0, identity_at(i)) for i in range(len(rows)))
        ):
            older = self._store.get_session_messages_through(
                session_id, int(rows[0]["store_id"]) - 1, limit=page,
            )
            if not older:
                break
            last_page_full = len(older) >= page
            rows = older + rows
            row_ids = [None] * len(older) + row_ids
            extra_pages += 1
        if not rows:
            return 0
        covered_rows = self._dag.covered_message_store_ids(
            session_id, [row["store_id"] for row in rows],
        )
        cursor = 0
        count = 0
        for index in range(len(unmapped)):
            match = None
            for position in range(cursor, len(rows)):
                if matches(index, identity_at(position)):
                    match = position
                    break
            if match is None or rows[match]["store_id"] not in covered_rows:
                break
            if covered_ids is not None:
                covered_ids.append(int(rows[match]["store_id"]))
            cursor = match + 1
            count += 1
        return count

    def _covering_leaf_tokens_not_yet_counted(self) -> int:
        """Summary tokens of leaves covering the last dropped covered prefix.

        Each leaf is counted once per compress() call, so a prefix dropped in
        two steps never charges the same summary twice.
        """
        store_ids = list(getattr(self, "_covered_prefix_store_ids", None) or ())
        if not store_ids or not self._session_id:
            return 0
        try:
            leaves = self._dag.covering_message_leaves(self._session_id, store_ids)
        except Exception:
            logger.debug("LCM covering-leaf lookup failed", exc_info=True)
            return 0
        counted = getattr(self, "_covered_prefix_leaf_ids_counted", None)
        if not isinstance(counted, set):
            counted = set()
            self._covered_prefix_leaf_ids_counted = counted
        total = 0
        for node_id, token_count in leaves:
            if node_id in counted:
                continue
            counted.add(node_id)
            total += max(0, int(token_count or 0))
        return total

    def _any_summary_route_is_openai_codex(self) -> bool:
        """Whether the primary or any fallback summary route can reach Codex.

        Escalation tries ``summary_fallback_models`` after the primary, each
        routed on its own; any one landing on the shared Hermes Codex client
        makes concurrent sweep calls unsafe. The detector also covers a live
        ``/model`` switch through the runtime main route.
        """
        models = [str(getattr(self._config, "summary_model", "") or "")]
        for fallback in getattr(self._config, "summary_fallback_models", None) or ():
            fallback = str(fallback or "").strip()
            if fallback and fallback not in models:
                models.append(fallback)
        return any(hermes_compression_route_is_openai_codex(model) for model in models)

    def _run_threshold_sweep_maintenance(
        self,
        *,
        target_tokens: int,
        pass_budget: int,
        deadline: float,
        focus_topic: Optional[str],
        allow_repair: bool,
        stop_reason: str,
    ) -> tuple[int, str]:
        """Bounded post-leaf work of a threshold sweep: one repair, then condensation.

        At most one degraded-node repair runs, only while a summary call still
        fits before ``deadline`` and the pass budget has room; it goes first so
        a repairable node is fixed before condensation folds it into a parent.
        Condensation then runs only while the summary frontier exceeds
        ``target_tokens``. Returns ``(condensation_passes, stop_reason)``; an
        ``active_target_reached`` stop is kept unless condensation itself was
        cut short.
        """
        if allow_repair and pass_budget > 0:
            self._degraded_repair_call_started = False
            self._maybe_repair_degraded_summary(deadline=deadline)
            if getattr(self, "_degraded_repair_call_started", False):
                pass_budget -= 1
            self._degraded_repair_call_started = False
        if stop_reason == "active_target_reached":
            if self._summary_frontier_tokens() <= target_tokens:
                return 0, stop_reason
            passes, condensation_stop = self._run_threshold_sweep_condensation(
                target_tokens=target_tokens,
                pass_budget=max(0, pass_budget),
                deadline=deadline,
                focus_topic=focus_topic,
            )
            if condensation_stop == "summary_prefix_target_reached":
                return passes, stop_reason
            return passes, condensation_stop
        return self._run_threshold_sweep_condensation(
            target_tokens=target_tokens,
            pass_budget=max(0, pass_budget),
            deadline=deadline,
            focus_topic=focus_topic,
        )

    def _check_compaction_cancelled(self) -> None:
        """Reject cancelled or superseded work before publishing derived state.

        This is cooperative containment, not a cross-database host transaction:
        already committed immutable nodes remain recoverable if cancellation
        arrives after publication. Raw source rows are never rolled back.
        """
        check = getattr(self._compaction_attempt_context, "cancel_check",
                        getattr(self, "_compression_cancelled_check", None))
        cancelled = callable(check) and check()
        try:
            from agent.conversation_compression import _caller_attempt_is_current
        except ImportError:
            pass  # Older hosts have no attempt-generation contract.
        else:
            cancelled = cancelled or not _caller_attempt_is_current(self)
        if cancelled:
            from agent.auxiliary_client import AuxiliaryExplicitCancellation
            raise AuxiliaryExplicitCancellation()

    def _resolve_compress_trigger(self, trigger: Optional[str]) -> str:
        """Why the host runs this compaction (``idle``, ``cache_expiry``, ...).

        Hermes filters compress() kwargs by an allow-list that does not include
        ``trigger``; it publishes the attempt's trigger as
        ``_compression_telemetry_seed["trigger_source"]`` on the engine right
        before dispatch instead. An explicit ``trigger`` wins. A seed object
        already consumed by an earlier compress() call is ignored so a stale
        idle seed cannot widen a later, unrelated compaction.
        """
        seed = getattr(self, "_compression_telemetry_seed", None)
        fresh_seed = isinstance(seed, dict) and seed is not getattr(
            self, "_consumed_compression_seed", None
        )
        if fresh_seed:
            # Consumed by this call even when an explicit trigger wins, so a
            # later call without ``trigger`` cannot pick up a leftover seed.
            self._consumed_compression_seed = seed
        if trigger:
            return str(trigger).strip().lower()
        if not fresh_seed:
            return ""
        return str(seed.get("trigger_source") or "").strip().lower()

    def _threshold_sweep_window_for(self, now: float) -> Optional[Dict[str, Any]]:
        """The current session's sweep wall-time window if ``now`` is inside it.

        A window whose sweep stopped for a budget, time or route reason stays
        in force until ``skip_until`` (its deadline, or a short cooldown after
        the stop when that is later): a sweep that ran into its deadline
        returns at or after it, and the host's next preflight pass must still
        see the exhausted window rather than open a fresh budget.
        """
        window = getattr(self, "_threshold_sweep_window", None)
        if not isinstance(window, dict):
            return None
        if (
            window.get("session_id") != self._session_id
            or window.get("conversation_id") != self._conversation_id
        ):
            return None
        try:
            end = float(window["deadline"])
            if window.get("last_stop") in _SWEEP_WINDOW_STOP_REASONS:
                end = max(end, float(window.get("skip_until") or end))
            if not (float(window["started"]) <= now < end):
                return None
        except (KeyError, TypeError, ValueError):
            return None
        return window

    def _finish_threshold_sweep_window(self) -> None:
        if not getattr(self, "_threshold_sweep_ran", False):
            return
        self._threshold_sweep_ran = False
        window = getattr(self, "_threshold_sweep_window", None)
        if isinstance(window, dict):
            telemetry = getattr(self, "_last_threshold_full_sweep", None) or {}
            stop_reason = str(telemetry.get("stop_reason") or "")
            if stop_reason == "sweep_window_exhausted":
                return
            window["last_stop"] = stop_reason
            if window["last_stop"] in _SWEEP_WINDOW_STOP_REASONS:
                try:
                    budget = max(0.0, float(window["deadline"]) - float(window["started"]))
                except (KeyError, TypeError, ValueError):
                    budget = _SWEEP_STOP_COOLDOWN_SECONDS
                cooldown = min(_SWEEP_STOP_COOLDOWN_SECONDS, budget)
                window["skip_until"] = max(
                    float(window.get("skip_until") or 0.0),
                    time.monotonic() + cooldown,
                )

    def _idle_compaction_has_grown(self, active_tokens: int) -> bool:
        """Mirror Hermes' idle growth guard: compact only after real new content.

        Requires the active context to exceed the last compaction's output by
        ``threshold_tokens x summary_target_ratio`` (0 = never compacted: no
        guard), so a host that re-admits an unchanged session every idle
        window gets a no-op instead of another summarization.
        """
        last = getattr(self, "last_compression_rough_tokens", 0)
        if not isinstance(last, int) or isinstance(last, bool) or last <= 0:
            return True
        try:
            floor = int(self.threshold_tokens * float(self.summary_target_ratio))
        except (AttributeError, TypeError, ValueError):
            floor = 0
        return active_tokens > last + max(0, floor)

    def compress(self, messages: List[Dict[str, Any]],
                 current_tokens: int = None,
                 focus_topic: Optional[str] = None,
                 force: bool = False,
                 trigger: Optional[str] = None) -> List[Dict[str, Any]]:
        """Run compaction and leave a terminal public status on every failure.

        ``trigger`` names why the host runs this attempt. ``idle`` and
        ``cache_expiry`` get a bounded below-threshold leaf policy (normal
        leaf pass limits, never a full sweep); other values change nothing.
        """
        context = self._compaction_attempt_context
        had_previous_check = hasattr(context, "cancel_check")
        previous_check = getattr(context, "cancel_check", None)
        context.cancel_check = getattr(self, "_compression_cancelled_check", None)
        # The sweep's wall-time budget starts here, so a slow ingest or a wait
        # for the run lock is charged to it rather than added on top.
        entry_monotonic = time.monotonic()
        acquired = False
        try:
            while not acquired:
                self._check_compaction_cancelled()
                acquired = self._compaction_run_lock.acquire(timeout=0.05)
            sid = ""
            try:
                self._check_compaction_cancelled()
                if messages:
                    self._maybe_reclassify_late_auxiliary_before_compaction_write()
                sid = self._thread_context_session_id()
                if sid:
                    # A child borrows the engine, not the parent's pending request.
                    self._auxiliary_checkpoint(sid, estimate=None)
                    if not messages:
                        self._last_compression_status = "noop"
                        self._last_compression_noop_reason = "empty message list"
                        self._retire_missing_native_checkpoint(messages)
                        return messages
                    if current_tokens is None or current_tokens <= 0:
                        current_tokens = self._current_auxiliary_prompt_tokens(sid) or current_tokens
                    result = self._compress_lcm_bypassed_session(
                        messages, current_tokens=current_tokens, focus_topic=focus_topic, force=force,
                    )
                    if isinstance(result, list):
                        self._retire_missing_native_checkpoint(result)
                    return result
                self._compress_boundary_marker = None
                self._compress_entry_monotonic = entry_monotonic
                self._compress_trigger = self._resolve_compress_trigger(trigger)
                result = self._compress_impl(
                    messages,
                    current_tokens=current_tokens,
                    focus_topic=focus_topic,
                    force=force,
                )
                self._remember_compress_boundary(messages, result)
                if isinstance(result, list):
                    self._retire_missing_native_checkpoint(result)
                if self._last_compression_status == "compacted" and isinstance(result, list):
                    # What this pass produced: Hermes' idle admission requires
                    # a floor's worth of new content above it before another
                    # idle compaction, so an unchanged session is not
                    # re-summarized every idle window.
                    self._remember_last_compression_rough_tokens(count_messages_tokens(result))
                return result
            except OversizedTurnError:
                # Status was set where the error was raised.
                raise
            except BaseException:
                self._last_compression_status = "error"
                self._last_compression_noop_reason = ""
                raise
            finally:
                if not sid:
                    self._compress_trigger = ""
                    self._active_replay_view_pending_send = False
                    self._close_threshold_sweep_prefetcher()
                    self._finish_threshold_sweep_window()
        finally:
            if had_previous_check:
                context.cancel_check = previous_check
            else:
                del context.cancel_check
            if acquired:
                self._compaction_run_lock.release()

    def _oversized_turn_admission_request(self, prompt_tokens: Optional[int]) -> bool:
        """During a boundary cooldown, ask for a no-summary compress() when needed.

        ``should_compress`` gets the host's figure but no messages.

        * If this request was already ingested by the turn-start hook (no
          compress() and no provider response since) and that view ends with
          the user turn being sent, the figure is paired with that replay view
          and the host list, and compress() is requested only if the newest
          turn cannot fit.
        * Otherwise (Hermes' cheap turn-start gate skips the engine hooks for
          a short transcript below the threshold, or the only ingested view is
          a completed transcript), the figure alone is the evidence: when it
          exceeds the provider budget, one admission pass is requested so
          compress() can see the messages. One per request: a provider
          response, a refusal or the next turn's ``pre_llm_call`` ends the
          request, so the next request gets its own pass.

        A request made here is tagged, so compress() runs no summary work if
        the turn fits after all: the cooldown still holds for backlog.
        """
        current = int(prompt_tokens) if prompt_tokens is not None and prompt_tokens > 0 else None
        view = (
            getattr(self, "_last_active_replay_messages", None)
            if getattr(self, "_active_replay_view_pending_send", False)
            else None
        )
        if view and isinstance(view[-1], dict) and view[-1].get("role") == "user":
            if self._oversized_newest_turn(
                list(view),
                current,
                host_counted_tokens=getattr(self, "_last_active_replay_source_host_tokens", None),
            ) is None:
                return False
        else:
            if current is None or getattr(self, "_oversized_turn_admission_spent", False):
                return False
            if not self._session_id or self._bypasses_lcm_context_management():
                return False
            budget = self._oversized_turn_guard_status().get("provider_budget")
            if budget is None or current <= int(budget):
                return False
        self._oversized_turn_only_request = True
        return True

    def _preflight_sees_oversized_newest_turn(
        self, messages: List[Dict[str, Any]], host_tokens: Optional[int] = None
    ) -> bool:
        """Preflight probe on the replay-safe view ingest just produced.

        ``host_tokens`` is the figure Hermes passed to should_compress() for
        this same list just before calling this hook; without it only the
        listed anchors count as overhead.
        """
        if not messages or not self._session_id:
            return False
        replay = None
        cached = getattr(self, "_cached_active_replay_messages", None)
        if callable(cached):
            try:
                replay = cached(messages)
            except Exception:  # pragma: no cover - the probe only decides whether to call compress()
                logger.debug("LCM oversized-turn preflight could not read the replay view", exc_info=True)
        return self._oversized_newest_turn(
            replay if replay is not None else messages,
            host_tokens,
            host_counted_messages=messages,
        ) is not None

    def _oversized_newest_turn(
        self,
        messages: List[Dict[str, Any]],
        current_tokens: Optional[int],
        host_counted_messages: Optional[List[Dict[str, Any]]] = None,
        host_counted_tokens: Optional[Tuple[int, str]] = None,
    ) -> Optional[OversizedTurnError]:
        if not messages or not self._session_id or self._bypasses_lcm_context_management():
            return None
        self._note_oversized_turn_guard_state()
        return find_oversized_newest_turn(
            messages,
            current_tokens=current_tokens,
            host_counted_messages=host_counted_messages,
            host_counted_tokens=host_counted_tokens,
            anchor_count=self._leading_anchor_count(messages),
            context_length=int(self.context_length or 0),
            reserve_tokens_floor=int(self._config.reserve_tokens_floor or 0),
            max_assembly_tokens=int(self._config.max_assembly_tokens or 0),
            tokenizer=active_tokenizer_name(),
        )

    def _oversized_turn_guard_status(self) -> Dict[str, Any]:
        return oversized_turn_guard_state(
            context_length=int(self.context_length or 0),
            reserve_tokens_floor=int(self._config.reserve_tokens_floor or 0),
            max_assembly_tokens=int(self._config.max_assembly_tokens or 0),
        )

    def _note_oversized_turn_guard_state(self) -> None:
        """Warn once per configuration when the recorded budget leaves no room."""
        state = self._oversized_turn_guard_status()
        if state["reason"] != GUARD_REASON_NO_BUDGET:
            return
        key = (state["context_length"], state["margin_tokens"])
        if getattr(self, "_oversized_turn_guard_warned", None) == key:
            return
        self._oversized_turn_guard_warned = key
        logger.warning(
            "LCM oversized-turn guard: context_length=%d leaves no budget after the %d-token "
            "margin (max(reserve_tokens_floor=%d, %d)); this configuration is invalid, so user "
            "turns are checked against the full %d-token window instead",
            state["context_length"],
            state["margin_tokens"],
            state["reserve_tokens_floor"],
            OVERSIZED_TURN_MIN_MARGIN_TOKENS,
            state["provider_budget"],
        )

    def _raise_if_oversized_newest_turn(
        self,
        messages: List[Dict[str, Any]],
        working_messages: List[Dict[str, Any]],
        current_tokens: Optional[int],
    ) -> None:
        # Size what will be sent (the replay-safe view), but take the host's
        # overhead gap against the list the host actually measured.
        error = self._oversized_newest_turn(
            working_messages, current_tokens, host_counted_messages=messages
        )
        if error is None:
            return
        # A refused turn consumes this compress() call; a cleanup-only request
        # armed by a hook must not leak into the next call. The refusal also
        # ends this request without a provider call, so the next attempt is a
        # new request and gets its own admission pass.
        self._preflight_cleanup_only = False
        self._oversized_turn_only_request = False
        self._oversized_turn_admission_spent = False
        try:
            error.store_id = self._get_store_id_map_for_messages(messages).get(id(messages[-1]))
        except Exception:  # pragma: no cover - the id is diagnostic only
            logger.debug("LCM could not map the oversized turn to a store row", exc_info=True)
        self._last_compression_status = "input_too_large"
        self._last_compression_noop_reason = str(error)
        self._last_overflow_recovery_failed = True
        self._last_oversized_turn = error.to_dict()
        logger.warning(
            "LCM newest user turn cannot fit the provider budget: %d turn + %d overhead (%s) "
            "> %d budget (context %d, margin %d, max_assembly %d, %d over); raising %s",
            error.newest_turn_tokens,
            error.overhead_tokens,
            error.overhead_source,
            error.provider_budget,
            error.context_length,
            error.reserve_tokens,
            error.max_assembly_tokens,
            error.overage_tokens,
            error.code,
        )
        raise error

    def _await_prefetched_leaf_summary(
        self,
        future: Any,
        summary_input_chunk: List[Dict[str, Any]],
        *,
        deadline: float,
    ) -> tuple[Optional[tuple[str, int]], List[Dict[str, Any]], int]:
        """Wait for a prefetched leaf summary of ``summary_input_chunk``.

        Returns ``(result, chunk, attempts_used)``: ``result`` is
        ``(summary, level)`` when the prefetched call succeeded. Otherwise
        ``chunk`` is what the inline rescue path should try next and
        ``attempts_used`` how many rescue attempts the prefetched call already
        consumed, mirroring a failed first inline attempt.
        """
        while True:
            self._check_compaction_cancelled()
            wait_for = deadline + _PREFETCH_RESULT_GRACE_SECONDS - time.monotonic()
            if wait_for <= 0:
                future.cancel()
                raise SummaryDeadlineExhausted(
                    "prefetched leaf summary did not finish within the sweep budget"
                )
            # Wait first, then read: on Python 3.11+ a worker's own
            # TimeoutError is indistinguishable from a wait timeout if both go
            # through future.result(timeout=...).
            done, _ = wait_for_futures((future,), timeout=min(0.5, wait_for))
            if not done:
                continue
            try:
                return future.result(), summary_input_chunk, 0
            except CancelledError:
                if not future.cancelled():
                    # The worker's own call was cancelled (host stop): that
                    # is a cancellation of the sweep, not a chunk to retry.
                    raise
                return None, summary_input_chunk, 0
            except SummaryDeadlineExhausted:
                raise
            except Exception as exc:
                if not self._is_retry_worthy_leaf_summary_error(exc):
                    raise
                smaller = self._next_leaf_rescue_chunk(
                    summary_input_chunk, count_messages_tokens(summary_input_chunk)
                )
                if not smaller or len(smaller) >= len(summary_input_chunk):
                    raise
                logger.warning(
                    "LCM prefetched leaf summary failed (%s); retrying inline with a "
                    "smaller oldest chunk (%d→%d messages)",
                    exc,
                    len(summary_input_chunk),
                    len(smaller),
                )
                return None, smaller, 1

    def _close_threshold_sweep_prefetcher(self) -> None:
        prefetcher = getattr(self, "_threshold_sweep_prefetcher", None)
        self._threshold_sweep_prefetcher = None
        if prefetcher is not None:
            try:
                prefetcher.close()
            except Exception:  # pragma: no cover - shutdown is best effort
                logger.debug("LCM sweep prefetcher shutdown failed", exc_info=True)

    def _remember_compress_boundary(
        self,
        messages: List[Dict[str, Any]],
        result: List[Dict[str, Any]],
    ) -> None:
        """Record what compress() consumed so the host's boundary flush is a no-op.

        Hermes closes an in-place compaction by calling
        ``on_session_end(sid, <pre-compaction list>)`` and then
        ``on_session_start(sid, boundary_reason="compression")``.  compress()
        has already ingested the whole pre-compaction list and rebased the
        cursor to the returned (shorter) list, so flushing the long list
        against the short cursor re-stores its tail and leaves the cursor at
        the long length, which then skips the next appended messages
        (upstream #645).
        """
        self._compress_boundary_marker = None
        if not messages or not self._session_id or self._bypasses_lcm_context_management():
            return
        fingerprint = compress_boundary_fingerprint(messages)
        if fingerprint is None:
            return
        self._compress_boundary_marker = {
            "session_id": self._session_id,
            "conversation_id": self._conversation_id,
            "input_len": len(messages),
            "input_fingerprint": fingerprint,
            "output_len": len(result) if isinstance(result, list) else -1,
            "cursor_after": self._ingest_cursor,
        }

    def _compress_impl(self, messages: List[Dict[str, Any]],
                       current_tokens: int = None,
                       focus_topic: Optional[str] = None,
                       force: bool = False) -> List[Dict[str, Any]]:
        """Main compaction entry point.

        1. Ingest any new messages into the store
        2. Identify messages outside the fresh tail
        3. Summarize them into DAG leaf nodes
        4. Check if condensation is needed
        5. Assemble new active context: summaries + fresh tail
        """
        # Guard-owned state describes one compress() call. Clear it on every
        # call, including an empty one, so a refusal never outlives the
        # request it was about. ``overflow_recovery_failed`` is only reset
        # here when the guard set it; an assembly attempt owns it otherwise.
        self._host_tokens_for_preflight = None
        if getattr(self, "_last_oversized_turn", None):
            self._last_overflow_recovery_failed = False
        self._last_oversized_turn = None
        if not messages:
            self._last_compression_status = "noop"
            self._last_compression_noop_reason = "empty message list"
            return messages

        self._last_compression_status = "running"
        self._last_compression_noop_reason = ""
        # Set by a hook that asked for this call only so the oversized-turn
        # guard can refuse (an admission pass). If the turn fits after all,
        # this call runs no summary work. Honoured only for the request the
        # hook saw (no compress() and no provider response since), so a
        # request the host never followed up cannot suppress later work.
        oversized_turn_only_request = bool(
            getattr(self, "_oversized_turn_only_request", False)
        ) and (
            bool(getattr(self, "_active_replay_view_pending_send", False))
            or self._compression_boundary_cooldown_active()
        )
        if oversized_turn_only_request:
            # One admission pass per request: should_compress() will not ask
            # again on the figure alone until the request ends (a provider
            # response, a refusal, or the next turn's pre_llm_call).
            self._oversized_turn_admission_spent = True
        self._oversized_turn_only_request = False
        self._covered_prefix_leaf_ids_counted = set()
        _compress_started = time.perf_counter()
        entry_clock = getattr(self, "_compress_entry_monotonic", None)
        self._compress_entry_monotonic = None
        sweep_clock_start = (
            float(entry_clock)
            if isinstance(entry_clock, (int, float)) and entry_clock <= time.monotonic()
            else time.monotonic()
        )

        if self._bypasses_lcm_context_management():
            return self._compress_lcm_bypassed_session(
                messages,
                current_tokens=current_tokens,
                focus_topic=focus_topic,
                force=force,
            )

        observed_prompt_tokens = current_tokens if current_tokens is not None else None
        force_overflow = self._should_force_overflow_recovery(
            observed_tokens=observed_prompt_tokens,
            messages=messages,
        )
        # NOTE: deliberately do NOT clear the spend guard on force_overflow.
        # force_overflow is automatic (set every turn the prompt exceeds the
        # assembly cap), which is exactly the sustained-over-cap state a runaway
        # compaction loop produces - clearing it per turn would defeat the guard
        # in the case it exists for. A tripped guard still converges the
        # emergency via deterministic L3 truncation (no LLM spend).
        recovery_assembly_cap = (
            self._overflow_recovery_assembly_cap(
                observed_tokens=observed_prompt_tokens,
                messages=messages,
            )
            if force_overflow
            else None
        )

        # Step 1: Ingest new messages into the immutable store. Work from a
        # replay-safe view so quarantined assistant loops do not enter summaries
        # or provider context after the durable row has been written.
        native_save = self._take_session_end_preflight(messages)
        working_messages = self._ingest_messages(messages)
        # The newest user turn is now stored byte-exact. If it cannot fit the
        # provider window by itself, no compaction can make this request
        # sendable, so fail loudly instead of returning an over-budget list.
        self._raise_if_oversized_newest_turn(messages, working_messages, current_tokens)
        save_evidence, save_leaf_inputs = self._session_end_leaf_inputs(messages, working_messages, native_save)
        save_published: dict[int, SummaryNode] = {}
        ingest_cleanup_changed_active_context = working_messages != messages
        preflight_cleanup_only = bool(
            self._preflight_cleanup_only
            and not force_overflow
            and not force
        ) or bool(oversized_turn_only_request and not force)
        self._preflight_cleanup_only = False
        if preflight_cleanup_only:
            sanitized_messages = self._sanitize_active_context_messages(
                working_messages,
                insert_missing_tool_stubs=False,
            )
            self._refresh_raw_backlog_debt(
                sanitized_messages,
                observed_tokens=observed_prompt_tokens,
            )
            self._ingest_cursor = len(sanitized_messages)
            self._last_compression_status = "sanitized"
            self._last_compression_noop_reason = ""
            self._write_generated_ignored_placeholder_hash_counts(
                self._generated_placeholder_digest_budget_for_active_replay(
                    sanitized_messages
                )
            )
            self._write_generated_ignored_placeholder_hash_ordinals(
                self._generated_placeholder_digest_ordinals_for_active_replay(
                    sanitized_messages
                )
            )
            return sanitized_messages
        anchor_source_messages = list(working_messages)
        pressure_messages = messages if len(messages) == len(working_messages) else working_messages
        leaf_compacted_this_turn = False
        leaf_l3_this_call = False
        dropped_replayed_scaffold_messages = False
        leaf_passes = 0
        # A host observation can lag (it describes the previous request), so
        # never let a smaller stale observation hide a larger counted prompt.
        estimated_active_tokens = max(
            observed_prompt_tokens
            if observed_prompt_tokens is not None and observed_prompt_tokens > 0
            else 0,
            count_messages_tokens(working_messages),
        )
        threshold_full_sweep_active = bool(
            self._config.threshold_full_sweep_enabled
            and not force_overflow
            and self.threshold_tokens > 0
            and estimated_active_tokens >= self.threshold_tokens
        )
        sweep_max_passes = max(1, _sweep_setting(
            self._config, "threshold_full_sweep_max_passes", _THRESHOLD_FULL_SWEEP_MAX_PASSES, int
        ))
        sweep_max_seconds = max(0.0, _sweep_setting(
            self._config, "threshold_full_sweep_max_seconds", _THRESHOLD_FULL_SWEEP_MAX_SECONDS, float
        ))
        sweep_min_call_seconds = self._threshold_sweep_min_call_seconds()
        sweep_parallelism = max(1, _sweep_setting(
            self._config, "threshold_full_sweep_parallelism", 1, int
        ))
        if sweep_parallelism > 1 and sweep_max_passes > 1:
            # Keep at least one call of the pass budget out of the initial
            # look-ahead, so a retry-worthy failure of the oldest chunk can
            # still be rescued when max_passes <= parallelism.
            sweep_parallelism = min(sweep_parallelism, sweep_max_passes - 1)
        elif sweep_max_passes <= 1:
            sweep_parallelism = 1
        if (
            threshold_full_sweep_active
            and sweep_parallelism > 1
            and self._any_summary_route_is_openai_codex()
        ):
            # Hermes shares one Codex client across auxiliary calls and closes
            # it when any one call times out, severing concurrent summaries.
            logger.warning(
                "LCM threshold full sweep parallelism %d ignored on the openai-codex "
                "summary route; running sequentially",
                sweep_parallelism,
            )
            sweep_parallelism = 1
        sweep_active_target = max(0, _sweep_setting(
            self._config, "threshold_full_sweep_target_tokens", 0, int
        ))
        sweep_deadline = sweep_clock_start + sweep_max_seconds
        sweep_window_skip_reason = ""
        if threshold_full_sweep_active:
            window = self._threshold_sweep_window_for(sweep_clock_start)
            if window is not None and not force:
                # Hermes re-runs preflight compression up to max_attempts
                # times per turn while the context stays above threshold.
                # Back-to-back sweeps share one wall-time window instead of
                # each starting a full budget, and a sweep that already ran
                # out of budget or routes is not retried within it.
                sweep_deadline = min(sweep_deadline, float(window["deadline"]))
                if window.get("last_stop") in _SWEEP_WINDOW_STOP_REASONS:
                    sweep_window_skip_reason = str(window["last_stop"])
            else:
                self._threshold_sweep_window = {
                    "session_id": self._session_id,
                    "conversation_id": self._conversation_id,
                    "started": sweep_clock_start,
                    "deadline": sweep_clock_start + sweep_max_seconds,
                    "last_stop": "",
                }
            # A skipped call must not touch the window: re-arming the cooldown
            # on every skipped turn would keep sliding it forward and lock
            # the sweep out for as long as turns keep arriving.
            self._threshold_sweep_ran = not sweep_window_skip_reason

        def sweep_call_fits() -> bool:
            remaining = sweep_deadline - time.monotonic()
            return remaining > 0 and remaining >= sweep_min_call_seconds

        def inline_slot_check() -> None:
            # Waiting for a shared call slot: give up at cancellation or once
            # no call fits before the deadline.
            self._check_compaction_cancelled()
            if not sweep_call_fits():
                raise SummaryDeadlineExhausted(
                    "no summary call fits the sweep budget while waiting for a call slot"
                )

        prefetcher: Optional[LeafSummaryPrefetcher] = None
        # Calls kept back from look-ahead prefetch for the oldest chunk's
        # inline rescue (up to two smaller retries after its first call).
        rescue_reserve = 0

        # Inline summary calls that started but did not become a persisted
        # pass (failed rescue attempts), for both sequential and parallel sweeps.
        inline_spent_calls = [0]

        def sweep_leaf_budget_used() -> int:
            """Leaf passes persisted plus calls submitted or spent beyond them."""
            used = leaf_passes + inline_spent_calls[0]
            if prefetcher is None:
                return used
            return used + prefetcher.pending() + prefetcher.wasted

        configured_sweep_target = int(self._config.summary_prefix_target_tokens)
        sweep_target_tokens = max(
            1,
            configured_sweep_target
            if configured_sweep_target > 0
            else int(self._config.leaf_chunk_tokens),
        )
        sweep_summary_prefix_before = (
            self._summary_frontier_tokens() if threshold_full_sweep_active else 0
        )
        if threshold_full_sweep_active:
            self._last_threshold_full_sweep = {
                "status": "running",
                "leaf_passes": 0,
                "condensation_passes": 0,
                "total_passes": 0,
                "duration_ms": 0.0,
                "tokens_before": estimated_active_tokens,
                "tokens_after": estimated_active_tokens,
                "summary_prefix_tokens_before": sweep_summary_prefix_before,
                "summary_prefix_tokens_after": sweep_summary_prefix_before,
                "summary_prefix_target_tokens": sweep_target_tokens,
                "stop_reason": "",
                "budget_exhausted": False,
                "max_passes": sweep_max_passes,
                "max_seconds": sweep_max_seconds,
                "min_call_seconds": sweep_min_call_seconds,
                "parallelism": sweep_parallelism,
                "active_target_tokens": sweep_active_target,
                "prefetch_submitted": 0,
                "prefetch_discarded": 0,
                "prefetch_wasted": 0,
            }
            if sweep_parallelism > 1:
                # Never reserve below the configured concurrency; queued
                # (not yet started) chunks are reclaimed at rescue time instead.
                rescue_reserve = min(2, max(0, sweep_max_passes - sweep_parallelism))
                prefetcher = LeafSummaryPrefetcher(
                    workers=sweep_parallelism,
                    summarize=lambda request, stop_check: self._run_leaf_summary_request(
                        request, deadline=sweep_deadline, stop_check=stop_check
                    ),
                )
                self._threshold_sweep_prefetcher = prefetcher
        critical_budget_pressure = self._critical_budget_pressure_reached(
            observed_tokens=observed_prompt_tokens,
            messages=working_messages,
        )
        deferred_maintenance_active = (
            not force_overflow
            and not threshold_full_sweep_active
            and self._should_run_deferred_maintenance(
                working_messages,
                observed_tokens=observed_prompt_tokens,
            )
        )
        if deferred_maintenance_active:
            self._lifecycle.record_maintenance_attempt(self._conversation_id)
        base_max_leaf_passes = 4 if self._config.dynamic_leaf_chunk_enabled else 1
        max_leaf_passes = base_max_leaf_passes
        if threshold_full_sweep_active:
            max_leaf_passes = sweep_max_passes
        if force and not force_overflow:
            max_leaf_passes = max(max_leaf_passes, self._config.manual_compaction_max_passes, 1)
        elif deferred_maintenance_active:
            max_leaf_passes = max(1, self._config.deferred_maintenance_max_passes)

        # Host idle / prompt-cache-expiry compaction: the host already
        # admitted it (idle gap, size above its floor, growth since the last
        # compaction), so summarize below threshold, bounded by the normal
        # leaf pass limits rather than a full sweep.
        idle_trigger = (
            getattr(self, "_compress_trigger", "") in _IDLE_COMPACTION_TRIGGERS
            and not force
            and not force_overflow
            and not threshold_full_sweep_active
        )
        idle_grown = idle_trigger and self._idle_compaction_has_grown(estimated_active_tokens)
        idle_trigger_active = bool(idle_trigger and idle_grown)
        # The growth guard holds whatever the host reported for the prompt
        # (``current_tokens`` may be None or 0 on an idle fire).
        idle_growth_blocked = bool(idle_trigger and not idle_grown)
        if sweep_window_skip_reason:
            # Leave the transcript as it is: the previous sweep of this window
            # already used the budget (or found no route).
            max_leaf_passes = 0
        below_threshold_leaf_gate = idle_growth_blocked or bool(
            self._config.enforce_compaction_threshold
            and not force
            and not force_overflow
            and not deferred_maintenance_active
            and not threshold_full_sweep_active
            and not idle_trigger_active
            and observed_prompt_tokens is not None
            and observed_prompt_tokens > 0
            and self.threshold_tokens > 0
            and estimated_active_tokens < self.threshold_tokens
        )

        explicit_focus_topic = focus_topic is not None

        noop_reason = "no eligible raw backlog outside fresh tail"
        sweep_stop_reason = ""
        if sweep_window_skip_reason:
            noop_reason = (
                "threshold full sweep skipped: the previous sweep in this window "
                f"stopped with {sweep_window_skip_reason}"
            )
            sweep_stop_reason = "sweep_window_exhausted"
        sweep_raw_drained = False
        dependent_reply_message_ids: set[int] = set()
        preexisting_dependent_reply_records = self._load_generated_ignored_dependent_reply_records()

        while leaf_passes < max_leaf_passes:
            if threshold_full_sweep_active and time.monotonic() >= sweep_deadline:
                # Deadline passed outright. A remaining budget that is merely
                # too short for one call is checked once the chunk is known,
                # since a summary already prefetched for it needs no new call.
                sweep_stop_reason = "time_budget_exhausted"
                noop_reason = "threshold full sweep time budget exhausted"
                break
            fresh_tail_start = self._fresh_tail_start(pressure_messages)

            # Keep only a real system prompt anchored. Gateway sessions may
            # pass only conversation messages, so index 0 can be an old user
            # turn; that must remain eligible for compaction instead of being
            # replayed forever as fresh-looking intent.
            leading_anchor_count = self._leading_anchor_count(working_messages)
            if fresh_tail_start <= leading_anchor_count:
                noop_reason = "no eligible raw backlog outside fresh tail"
                if threshold_full_sweep_active:
                    sweep_raw_drained = True
                    sweep_stop_reason = "raw_prefix_drained"
                break

            candidate_start = leading_anchor_count
            while (
                candidate_start < fresh_tail_start
                and self._is_replayed_context_scaffold_message(working_messages[candidate_start])
            ):
                candidate_start += 1
            if candidate_start > leading_anchor_count:
                dropped_replayed_scaffold_messages = True
                working_messages = working_messages[:leading_anchor_count] + working_messages[candidate_start:]
                pressure_messages = pressure_messages[:leading_anchor_count] + pressure_messages[candidate_start:]
                candidate_start = leading_anchor_count
                fresh_tail_start = self._fresh_tail_start(pressure_messages)
                if fresh_tail_start <= leading_anchor_count:
                    noop_reason = "selected leaf chunk lacks raw store lineage"
                    if threshold_full_sweep_active:
                        # Only replayed summaries were left: nothing raw to sweep.
                        sweep_raw_drained = True
                    break

            if candidate_start < fresh_tail_start:
                self._current_compress_store_ids_by_message_id = self._get_store_id_map_for_messages(
                    working_messages[leading_anchor_count:]
                )
                compactable_pairs = list(
                    zip(
                        working_messages[candidate_start:fresh_tail_start],
                        pressure_messages[candidate_start:fresh_tail_start],
                    )
                )
                kept_working: list[Dict[str, Any]] = []
                kept_pressure: list[Dict[str, Any]] = []
                dropped_ignored_backlog = False
                drop_dependent_reply = False
                for working_msg, pressure_msg in compactable_pairs:
                    role = str(working_msg.get("role") or "")
                    content_text = text_content_for_pattern_matching(working_msg.get("content")) or ""
                    generated_dependent_reply = self._is_generated_ignored_dependent_reply(
                        working_msg,
                        content_text,
                    )
                    volatile_digest = self._active_replay_placeholder_digest(content_text)
                    generated_volatile_placeholder = (
                        self._is_volatile_ignored_quarantine_placeholder(working_msg, content_text)
                        and volatile_digest is not None
                        and volatile_digest in self._load_generated_ignored_placeholder_hashes()
                    )
                    if (
                        self._matches_ignore_message_patterns(working_msg)
                        or self._matches_ignore_message_patterns(pressure_msg)
                        or self._mapped_stored_row_matches_ignore_message_patterns(working_msg)
                        or self._is_ignored_active_replay_placeholder(working_msg, content_text)
                        or generated_volatile_placeholder
                    ):
                        dropped_ignored_backlog = True
                        if role in {"user", "system", "tool", "assistant"}:
                            drop_dependent_reply = True
                        continue
                    if generated_dependent_reply:
                        dependent_reply_message_ids.add(id(working_msg))
                        if role in {"assistant", "tool"}:
                            drop_dependent_reply = True
                    if drop_dependent_reply and role in {"assistant", "tool"}:
                        dependent_reply_message_ids.add(id(working_msg))
                        self._remember_generated_ignored_dependent_reply(working_msg, content_text)
                    if role in {"user", "system"}:
                        drop_dependent_reply = False
                    kept_working.append(working_msg)
                    kept_pressure.append(pressure_msg)
                drop_dependent_reply_into_tail = drop_dependent_reply
                if dropped_ignored_backlog:
                    dropped_replayed_scaffold_messages = True
                    working_messages = (
                        working_messages[:candidate_start]
                        + kept_working
                        + working_messages[fresh_tail_start:]
                    )
                    pressure_messages = (
                        pressure_messages[:candidate_start]
                        + kept_pressure
                        + pressure_messages[fresh_tail_start:]
                    )
                    fresh_tail_start = self._fresh_tail_start(pressure_messages)
                if drop_dependent_reply_into_tail:
                    tail_scan_start = max(fresh_tail_start, leading_anchor_count)
                    pending_tail_dependents: list[tuple[Dict[str, Any], str]] = []
                    saw_tail_boundary = False
                    for tail_msg in working_messages[tail_scan_start:]:
                        if not isinstance(tail_msg, dict):
                            continue
                        tail_role = str(tail_msg.get("role") or "")
                        if tail_role in {"user", "system"}:
                            saw_tail_boundary = True
                            break
                        if tail_role in {"assistant", "tool"}:
                            tail_text = text_content_for_pattern_matching(tail_msg.get("content")) or ""
                            self._remember_generated_ignored_dependent_reply(tail_msg, tail_text)
                            pending_tail_dependents.append((tail_msg, tail_text))
                    if saw_tail_boundary or leading_anchor_count > 0 or kept_working:
                        for tail_msg, _tail_text in pending_tail_dependents:
                            dependent_reply_message_ids.add(id(tail_msg))
                if dropped_ignored_backlog and fresh_tail_start <= leading_anchor_count:
                    noop_reason = "selected leaf chunk lacks raw store lineage"
                    if threshold_full_sweep_active:
                        sweep_raw_drained = True
                    break

            # Auto-derive focus topic from the post-filter compaction view when
            # not explicitly provided.  The derived focus is summarizer-visible,
            # so it must follow the same ignored-message filtering as the leaf
            # chunk itself.
            if not explicit_focus_topic:
                focus_topic = self._derive_auto_focus_topic(working_messages)
            # The derived focus comes from the newest user turns while a leaf
            # pass summarizes the OLDEST chunk; applying it there biases old
            # summaries toward the current topic. Leaf auto-focus is opt-in;
            # an explicit focus topic always applies.
            leaf_focus_topic = (
                focus_topic
                if explicit_focus_topic or self._config.auto_focus_leaf_enabled
                else None
            )

            candidate_raw = working_messages[leading_anchor_count:fresh_tail_start]
            if not candidate_raw:
                noop_reason = "no eligible raw backlog outside fresh tail"
                if threshold_full_sweep_active:
                    sweep_raw_drained = True
                    sweep_stop_reason = "raw_prefix_drained"
                break

            already_compacted = self._already_compacted_raw_prefix_len(candidate_raw)
            if already_compacted:
                # An interrupted earlier compaction already published leaves
                # for these rows; the DAG represents them. Drop them from the
                # raw view instead of summarizing them a second time.
                logger.info(
                    "LCM compaction skipped %d raw message(s) already covered by "
                    "published leaf summaries",
                    already_compacted,
                )
                dropped_replayed_scaffold_messages = True
                cut = leading_anchor_count + already_compacted
                # The leaves covering these rows stand in for them in the
                # assembled context: swap the raw size for the summary size.
                estimated_active_tokens = max(
                    0,
                    estimated_active_tokens
                    - count_messages_tokens(candidate_raw[:already_compacted])
                    + self._covering_leaf_tokens_not_yet_counted(),
                )
                working_messages = working_messages[:leading_anchor_count] + working_messages[cut:]
                pressure_messages = pressure_messages[:leading_anchor_count] + pressure_messages[cut:]
                continue

            pressure_candidate_raw = pressure_messages[leading_anchor_count:fresh_tail_start]
            raw_tokens_outside_tail = count_messages_tokens(pressure_candidate_raw)
            if threshold_full_sweep_active:
                working_leaf_chunk_tokens = self._working_leaf_chunk_tokens(
                    raw_tokens_outside_tail
                )
                if prefetcher is not None:
                    planning_focus_topic = leaf_focus_topic

                    def prepare_prefetch(chunk, _focus=planning_focus_topic):
                        inputs = [
                            message for message in chunk
                            if id(message) not in dependent_reply_message_ids
                        ]
                        if not inputs:
                            return None
                        return (
                            tuple(id(message) for message in inputs),
                            self._prepare_leaf_summary_request(inputs, focus_topic=_focus),
                        )

                    def prefetch_slot_available() -> bool:
                        # Every submitted call counts against the pass budget
                        # until it is persisted or cancelled before starting,
                        # so a sweep never spends more calls than max_passes.
                        # Younger chunks also leave rescue room for the
                        # oldest one: a retry-worthy failure there must not
                        # find the budget already taken by look-ahead work.
                        # With nothing pending the next submission is the
                        # oldest chunk itself, which may use the reserve.
                        limit = max_leaf_passes
                        if prefetcher.pending() > 0:
                            limit -= rescue_reserve
                        return (
                            sweep_leaf_budget_used() < limit
                            and sweep_call_fits()
                        )

                    def keep_planning(planned_chunks, _active=estimated_active_tokens):
                        if sweep_active_target <= 0:
                            return True
                        expected_saving = sum(
                            count_messages_tokens(chunk) for chunk in planned_chunks
                        ) * (1.0 - _PREFETCH_SUMMARY_RATIO_ESTIMATE)
                        return _active - expected_saving > sweep_active_target

                    sizing_raw = (
                        pressure_candidate_raw
                        if len(pressure_candidate_raw) == len(candidate_raw)
                        else candidate_raw
                    )

                    def select_chunk(
                        rest,
                        position,
                        _sizing=sizing_raw,
                        _backlog=raw_tokens_outside_tail,
                        _limit=working_leaf_chunk_tokens,
                    ):
                        # Size each chunk from the backlog left at its own
                        # position, as the sequential sweep would on that pass.
                        limit = _limit
                        if position:
                            consumed = count_messages_tokens(_sizing[:position])
                            limit = self._working_leaf_chunk_tokens(max(0, _backlog - consumed))
                        return self._select_oldest_leaf_chunk(rest, limit)

                    to_compact = prefetcher.plan(
                        candidate_raw,
                        select=select_chunk,
                        prepare=prepare_prefetch,
                        # Queue one extra round so a worker that frees up
                        # starts the next chunk at once instead of waiting for
                        # the oldest (in-order) result. Concurrency stays at
                        # ``sweep_parallelism``; a queued chunk that starts too
                        # late refuses itself before any provider request.
                        max_chunks=sweep_parallelism * 2,
                        can_submit=prefetch_slot_available,
                        keep_planning=keep_planning,
                    )
                else:
                    to_compact = self._select_oldest_leaf_chunk(
                        candidate_raw,
                        working_leaf_chunk_tokens,
                    )
            elif self._config.dynamic_leaf_chunk_enabled:
                working_leaf_chunk_tokens = self._working_leaf_chunk_tokens(raw_tokens_outside_tail)
                if raw_tokens_outside_tail < working_leaf_chunk_tokens and not force_overflow and not force:
                    if not (deferred_maintenance_active and critical_budget_pressure):
                        noop_reason = (
                            "raw backlog outside fresh tail is below leaf chunk threshold"
                        )
                        break
                if force_overflow:
                    to_compact = candidate_raw
                else:
                    to_compact = self._select_oldest_leaf_chunk(candidate_raw, working_leaf_chunk_tokens)
            else:
                if raw_tokens_outside_tail < self._config.leaf_chunk_tokens and not force_overflow and not force:
                    if not (deferred_maintenance_active and critical_budget_pressure):
                        noop_reason = (
                            "raw backlog outside fresh tail is below leaf chunk threshold"
                        )
                        break
                to_compact = candidate_raw

            if not to_compact:
                noop_reason = "no eligible leaf chunk selected"
                break

            if below_threshold_leaf_gate:
                # Normal (non-forced, non-overflow, non-maintenance) calls are
                # threshold-gated: deterministic cleanup above (ignored-backlog
                # and replayed-scaffold drops) still runs, but no summary is
                # produced while the active context is below threshold_tokens.
                noop_reason = (
                    "idle compaction: no new content since the last compaction"
                    if getattr(self, "_compress_trigger", "") in _IDLE_COMPACTION_TRIGGERS
                    else "active context is below compaction threshold"
                )
                break

            selected_raw_chunk = to_compact
            summary_input_chunk = [
                message for message in selected_raw_chunk if id(message) not in dependent_reply_message_ids
            ]
            prefetched_summary = (
                prefetcher.take(selected_raw_chunk, summary_input_chunk)
                if prefetcher is not None and summary_input_chunk
                else None
            )
            if (
                threshold_full_sweep_active
                and summary_input_chunk
                and prefetched_summary is None
            ):
                if not sweep_call_fits():
                    # Starting a call that cannot finish before the deadline
                    # only wastes spend, stores a degraded summary and can get
                    # the provider marked unhealthy by the host. Stop cleanly.
                    sweep_stop_reason = "time_budget_exhausted"
                    noop_reason = "threshold full sweep time budget exhausted"
                    break
                if prefetcher is not None and sweep_leaf_budget_used() >= max_leaf_passes:
                    # The oldest chunk goes first: take budget back from
                    # tail-most queued chunks whose call has not started
                    # instead of discarding every prefetched summary.
                    prefetcher.reclaim_queued(
                        sweep_leaf_budget_used() - max_leaf_passes + 1
                    )
                if sweep_leaf_budget_used() >= max_leaf_passes:
                    # Calls already spent on prefetched or dropped chunks used
                    # up the budget; an inline call would overspend it.
                    sweep_stop_reason = "pass_budget_exhausted"
                    noop_reason = "threshold full sweep pass budget exhausted"
                    break
            if not summary_input_chunk:
                compacted_chunk = selected_raw_chunk
                source_tokens = count_messages_tokens(selected_raw_chunk)
                summary_text = (
                    "Filtered replies derived from ignored messages.\n"
                    "[Expand for details: ignored-dependent reply]"
                )
                _level = 0
                _rescue_attempts = 0
            else:
                # Pre-compaction extraction: best-effort, never blocks compaction.
                # Use the same dependency-filtered view as summarization so ignored
                # turns cannot leak through derived assistant/tool replies.
                if self._config.extraction_enabled and (
                    not threshold_full_sweep_active or sweep_call_fits()
                ):
                    extraction_timeout = None
                    if threshold_full_sweep_active:
                        extraction_timeout = max(0.001, sweep_deadline - time.monotonic())
                    self._run_pre_compaction_extraction(
                        summary_input_chunk,
                        timeout_seconds=extraction_timeout,
                        deadline=sweep_deadline if threshold_full_sweep_active else None,
                    )
                if bool(
                    getattr(
                        self._config,
                        "assertion_extraction_enabled",
                        False,
                    )
                ):
                    self._schedule_pre_compaction_assertions(summary_input_chunk)

                try:
                    summary_kwargs: dict[str, Any] = {"focus_topic": leaf_focus_topic}
                    if threshold_full_sweep_active:
                        summary_kwargs["deadline"] = sweep_deadline
                    prefetched_result = None
                    rescue_chunk = summary_input_chunk
                    prefetch_attempts = 0
                    if prefetched_summary is not None and prefetcher is not None:
                        try:
                            (
                                prefetched_result,
                                rescue_chunk,
                                prefetch_attempts,
                            ) = self._await_prefetched_leaf_summary(
                                prefetched_summary,
                                summary_input_chunk,
                                deadline=sweep_deadline,
                            )
                        except (SummaryRoutesUnavailable, SummaryDeadlineExhausted):
                            # Refused before any request, or stopped at the
                            # deadline: the sweep ends here either way and no
                            # later pass needs the budget.
                            raise
                        except BaseException:
                            # The taken call started (or may have) and produced
                            # no persisted pass.
                            prefetcher.wasted += 1
                            raise
                        if prefetched_result is None and prefetch_attempts:
                            # The failed prefetched call was spent.
                            prefetcher.wasted += 1
                    attempt_cap = None
                    if prefetched_result is None and threshold_full_sweep_active:
                        wanted_attempts = 3 - (
                            prefetch_attempts
                            if prefetched_summary is not None
                            else 0
                        )
                        remaining_calls = max_leaf_passes - sweep_leaf_budget_used()
                        if prefetcher is not None and remaining_calls < wanted_attempts:
                            # The oldest chunk comes first: reclaim budget from
                            # tail-most queued chunks whose call has not started
                            # rather than stop the sweep with nothing persisted.
                            remaining_calls += prefetcher.reclaim_queued(
                                wanted_attempts - max(0, remaining_calls)
                            )
                        if remaining_calls <= 0:
                            raise _SweepPassBudgetExhausted()
                        # Inline rescue may not start more calls than the
                        # budget has left; the 3-attempt total is applied
                        # separately (prior prefetched attempt via max_attempts).
                        attempt_cap = remaining_calls
                        if prefetched_summary is not None and prefetch_attempts:
                            summary_kwargs["max_attempts"] = 3 - prefetch_attempts
                    if prefetched_result is not None:
                        compacted_chunk = summary_input_chunk
                        source_tokens = count_messages_tokens(summary_input_chunk)
                        summary_text, _level = prefetched_result
                        _rescue_attempts = 1
                    else:
                        started_before = getattr(self, "_leaf_summary_calls_started", 0)
                        self._leaf_rescue_attempt_cap = attempt_cap
                        try:
                            with (
                                prefetcher.inline_call_slot(inline_slot_check)
                                if prefetcher is not None
                                else contextlib.nullcontext()
                            ):
                                (
                                    compacted_chunk,
                                    source_tokens,
                                    summary_text,
                                    _level,
                                    _rescue_attempts,
                                ) = self._summarize_leaf_chunk_with_rescue(
                                    rescue_chunk,
                                    **summary_kwargs,
                                )
                        except BaseException:
                            inline_spent_calls[0] += (
                                getattr(self, "_leaf_summary_calls_started", 0) - started_before
                            )
                            raise
                        finally:
                            self._leaf_rescue_attempt_cap = None
                        # Started attempts before the one that persists.
                        inline_spent_calls[0] += max(
                            0, getattr(self, "_leaf_summary_calls_started", 0) - started_before - 1
                        )
                except _SweepPassBudgetExhausted:
                    sweep_stop_reason = "pass_budget_exhausted"
                    noop_reason = "threshold full sweep pass budget exhausted"
                    break
                except SummaryRoutesUnavailable as exc:
                    if not threshold_full_sweep_active:
                        raise
                    # Every summary route is held open by the circuit breaker
                    # or spend guard: stop with persisted progress instead of
                    # storing a degraded fallback for each remaining chunk.
                    sweep_stop_reason = "summary_routes_unavailable"
                    noop_reason = "threshold full sweep summary routes unavailable"
                    logger.warning(
                        "LCM threshold full sweep stopped after %d leaf pass(es): %s",
                        leaf_passes,
                        exc,
                    )
                    break
                except SummaryDeadlineExhausted as exc:
                    if not threshold_full_sweep_active:
                        raise
                    sweep_stop_reason = "time_budget_exhausted"
                    noop_reason = "threshold full sweep time budget exhausted"
                    logger.info(
                        "LCM threshold full sweep stopped before another summary call "
                        "after %d leaf pass(es): %s",
                        leaf_passes,
                        exc,
                    )
                    break
                except SummaryRescueBudgetExhausted as exc:
                    if not threshold_full_sweep_active:
                        raise
                    # The rescue was cut short by the call budget.
                    sweep_stop_reason = "pass_budget_exhausted"
                    noop_reason = "threshold full sweep pass budget exhausted"
                    logger.info(
                        "LCM threshold full sweep used its call budget after %d leaf pass(es): %s",
                        leaf_passes,
                        exc,
                    )
                    break
                except Exception as exc:
                    if type(exc).__name__ in {"AuxiliaryExplicitCancellation", "CancelledError"}:
                        raise
                    if threshold_full_sweep_active and leaf_compacted_this_turn:
                        sweep_stop_reason = "leaf_summary_error"
                        logger.warning(
                            "LCM threshold full sweep stopped after %d persisted leaf pass(es): %s",
                            leaf_passes,
                            exc,
                        )
                        break
                    raise
            compacted_summary_ids = {id(message) for message in compacted_chunk}
            compacted_positions = [
                idx for idx, message in enumerate(selected_raw_chunk) if id(message) in compacted_summary_ids
            ]
            last_compacted_raw_pos = max(compacted_positions) if compacted_positions else len(compacted_chunk) - 1
            last_consumed_raw_pos = last_compacted_raw_pos
            while (
                last_consumed_raw_pos + 1 < len(selected_raw_chunk)
                and id(selected_raw_chunk[last_consumed_raw_pos + 1]) in dependent_reply_message_ids
            ):
                last_consumed_raw_pos += 1
            source_lookup_chunk = selected_raw_chunk[: last_consumed_raw_pos + 1]
            selected_raw_len = len(source_lookup_chunk)
            remaining_messages = working_messages[leading_anchor_count + selected_raw_len:]
            source_tokens = count_messages_tokens(source_lookup_chunk)

            source_lineage_chunk = [
                message for message in source_lookup_chunk if id(message) not in dependent_reply_message_ids
            ]
            source_store_ids = self._get_store_ids_for_messages(source_lineage_chunk)
            # Chat order: a message the host changed is stored after its neighbours.
            source_store_ids = list(dict.fromkeys(source_store_ids))
            consumed_store_ids = self._get_store_ids_for_messages(source_lookup_chunk)
            consumed_store_ids = sorted(dict.fromkeys(consumed_store_ids))
            if source_lineage_chunk and not source_store_ids:
                # A summary of real messages with no raw lineage would be an
                # unexpandable leaf that duplicates whatever already covers
                # those rows. Keep the raw messages in context instead.
                logger.warning(
                    "LCM leaf summary discarded: %d summarized message(s) have no raw "
                    "store lineage after the frontier",
                    len(source_lineage_chunk),
                )
                noop_reason = "selected leaf chunk lacks raw store lineage"
                if threshold_full_sweep_active and not sweep_stop_reason:
                    sweep_stop_reason = "leaf_summary_error"
                break
            earliest_at, latest_at = self._store.get_time_bounds(source_store_ids)
            summary_tokens = count_tokens(summary_text)

            node = SummaryNode(
                session_id=self._session_id,
                depth=0,
                summary=summary_text,
                token_count=summary_tokens,
                source_token_count=source_tokens,
                source_ids=source_store_ids,
                source_type="messages",
                created_at=time.time(),
                earliest_at=earliest_at,
                latest_at=latest_at,
                expand_hint=self._extract_expand_hint(summary_text),
            )
            self._check_compaction_cancelled()
            self._dag.add_node(node)
            self._record_summary_level(node, _level)
            if int(_level or 0) >= 3:
                leaf_l3_this_call = True
            if save_leaf_inputs:
                expected_sources = [
                    entry[1] for msg in source_lineage_chunk
                    if (entry := save_leaf_inputs.get(id(msg))) is not None and entry[0] is msg
                ]
                if (node.node_id > 0 and expected_sources and len(expected_sources) == len(source_lineage_chunk)
                        and expected_sources == source_store_ids):
                    save_published[node.node_id] = node
            self._invalidate_rollups_for_published_node(node)
            self._maybe_gc_compacted_tool_results(compacted_chunk, source_store_ids)
            # Never move the frontier backwards: a pass whose rows could not
            # be mapped must not reopen already-compacted history. Never move it
            # past the row of a message still in the chat either: rows are not
            # in chat order once the host changed a message.
            frontier = int(self._last_compacted_store_id or 0)
            still_raw = [
                store_id for msg in remaining_messages
                if (store_id := self._current_compress_store_ids_by_message_id.get(id(msg)) or 0) > frontier
            ]
            self._last_compacted_store_id = max(
                frontier, min([max(consumed_store_ids, default=0), *(store_id - 1 for store_id in still_raw)]),
            )
            self._persist_frontier_marker()

            pressure_remaining_messages = pressure_messages[leading_anchor_count + selected_raw_len:]
            working_messages = working_messages[:leading_anchor_count] + remaining_messages
            pressure_messages = pressure_messages[:leading_anchor_count] + pressure_remaining_messages
            leaf_compacted_this_turn = True
            leaf_passes += 1
            estimated_active_tokens = max(0, estimated_active_tokens - source_tokens + summary_tokens)

            if threshold_full_sweep_active:
                if sweep_active_target > 0 and estimated_active_tokens <= sweep_active_target:
                    sweep_stop_reason = "active_target_reached"
                    break
                leading_anchor_count = self._leading_anchor_count(working_messages)
                remaining_fresh_tail_start = self._fresh_tail_start(pressure_messages)
                remaining_raw = working_messages[
                    leading_anchor_count:remaining_fresh_tail_start
                ]
                if not remaining_raw:
                    sweep_raw_drained = True
                    sweep_stop_reason = "raw_prefix_drained"
                    break
                continue

            if not self._config.dynamic_leaf_chunk_enabled and not force:
                break

            if not force_overflow and not force:
                if (
                    not deferred_maintenance_active
                    and not idle_trigger_active
                    and self.threshold_tokens > 0
                    and estimated_active_tokens < self.threshold_tokens
                ):
                    break
                leading_anchor_count = self._leading_anchor_count(working_messages)
                remaining_fresh_tail_start = self._fresh_tail_start(pressure_messages)
                remaining_raw = working_messages[
                    leading_anchor_count:remaining_fresh_tail_start
                ]
                if not remaining_raw:
                    break
                pressure_remaining_raw = pressure_messages[
                    leading_anchor_count:remaining_fresh_tail_start
                ]
                remaining_raw_tokens = count_messages_tokens(pressure_remaining_raw)
                remaining_threshold = self._working_leaf_chunk_tokens(remaining_raw_tokens)
                if remaining_raw_tokens < remaining_threshold:
                    if not (deferred_maintenance_active and critical_budget_pressure):
                        break

        if prefetcher is not None:
            # Stop prefetched work as soon as leaf passes end: nothing queued
            # may start during condensation or assembly, and its counters
            # must be final before telemetry and the condensation budget.
            self._close_threshold_sweep_prefetcher()
        sweep_spent_calls = inline_spent_calls[0] + (
            prefetcher.wasted if prefetcher is not None else 0
        )
        if (
            threshold_full_sweep_active
            and not sweep_raw_drained
            and not sweep_stop_reason
            and leaf_passes >= max_leaf_passes
        ):
            sweep_stop_reason = "pass_budget_exhausted"

        condensation_passes = 0
        sweep_condensed_without_leaf = False
        if (
            threshold_full_sweep_active
            and not leaf_compacted_this_turn
            and sweep_raw_drained
            and self._summary_frontier_tokens() > sweep_target_tokens
        ):
            # Nothing raw is eligible but an earlier partial sweep left the
            # summary prefix over its target: condense it within this sweep's
            # remaining budget instead of returning a no-op.
            condensation_passes, sweep_stop_reason = self._run_threshold_sweep_maintenance(
                target_tokens=sweep_target_tokens,
                pass_budget=max(0, sweep_max_passes - leaf_passes - sweep_spent_calls),
                deadline=sweep_deadline,
                focus_topic=focus_topic,
                allow_repair=True,
                stop_reason=sweep_stop_reason,
            )
            sweep_condensed_without_leaf = condensation_passes > 0

        if not leaf_compacted_this_turn and not sweep_condensed_without_leaf:
            self._refresh_raw_backlog_debt(
                working_messages,
                observed_tokens=observed_prompt_tokens,
            )
            if force_overflow and len(messages) >= 1:
                leading_anchor_count = self._leading_anchor_count(working_messages)
                compressed = self._assemble_overflow_recovery_context(
                    working_messages[0] if leading_anchor_count else None,
                    working_messages[leading_anchor_count:],
                    assembly_cap_override=recovery_assembly_cap,
                )
                return self._finalize_forced_overflow_result(
                    working_messages,
                    compressed,
                    assembly_cap_override=recovery_assembly_cap,
                    ingest_cleanup_changed_active_context=ingest_cleanup_changed_active_context,
                )
            active_context_messages = self._drop_preexisting_generated_ignored_dependent_eof_replies(
                working_messages,
                preexisting_dependent_reply_records,
            )
            if dropped_replayed_scaffold_messages:
                leading_anchor_count = self._leading_anchor_count(active_context_messages)
                anchor_leading_count = self._leading_anchor_count(anchor_source_messages)
                self._pending_context_anchor_messages = anchor_source_messages[anchor_leading_count:]
                try:
                    sanitized_messages = self._assemble_context(
                        active_context_messages[0] if leading_anchor_count else None,
                        active_context_messages[leading_anchor_count:],
                        assembly_cap_override=recovery_assembly_cap,
                    )
                finally:
                    self._pending_context_anchor_messages = None
            else:
                sanitized_messages = self._sanitize_active_context_messages(
                    active_context_messages,
                    insert_missing_tool_stubs=False,
                )
            if sanitized_messages != working_messages or ingest_cleanup_changed_active_context:
                # _ingest_messages() already advanced the cursor to the original
                # active-context length. If the host continues from a sanitized
                # or reassembled context, keeping the old cursor could make the
                # next appended messages look already ingested. This applies to
                # content-only cleanup as well as dropped-message cleanup.
                self._ingest_cursor = len(sanitized_messages)
                self._last_compression_status = "sanitized"
                self._last_compression_noop_reason = ""
            else:
                if dropped_replayed_scaffold_messages:
                    # The active context changed even though no new leaf node was
                    # written. Keep the cursor aligned with the returned context
                    # so the next appended turn is ingested instead of skipped.
                    self._ingest_cursor = len(sanitized_messages)
                self._last_compression_status = "noop"
                self._last_compression_noop_reason = noop_reason
                logger.info("LCM compression no-op: %s", noop_reason)
            if threshold_full_sweep_active:
                duration_ms = (time.perf_counter() - _compress_started) * 1000.0
                self._last_threshold_full_sweep = {
                    **self._last_threshold_full_sweep,
                    "status": "noop",
                    "duration_ms": round(duration_ms, 3),
                    "stop_reason": sweep_stop_reason or noop_reason,
                    "budget_exhausted": sweep_stop_reason
                    in {"pass_budget_exhausted", "time_budget_exhausted"},
                    "prefetch_submitted": prefetcher.submitted if prefetcher is not None else 0,
                    "prefetch_discarded": prefetcher.discarded if prefetcher is not None else 0,
                    "prefetch_wasted": sweep_spent_calls,
                }
            self._write_generated_ignored_placeholder_hash_counts(
                self._generated_placeholder_digest_budget_for_active_replay(sanitized_messages)
            )
            self._write_generated_ignored_placeholder_hash_ordinals(
                self._generated_placeholder_digest_ordinals_for_active_replay(sanitized_messages)
            )
            if self._last_compression_status == "noop" and not dropped_replayed_scaffold_messages:
                return self._preserve_session_end_noop_view(messages, sanitized_messages)
            return sanitized_messages

        # Step 6: Check if condensation is needed. A threshold full sweep
        # condenses once the eligible raw prefix has been drained or its
        # active-token target was reached, and shares the same total
        # pass/deadline budget as its leaf work.
        if not force_overflow and not threshold_full_sweep_active and not leaf_l3_this_call:
            # Bounded opportunistic repair of an earlier deterministic-fallback
            # node, now that the summarizer just succeeded. It runs before
            # condensation so a repairable degraded node is fixed before it can
            # be folded into a parent, and is skipped (without spending an
            # attempt) when this call's own leaf pass fell back to L3.
            self._maybe_repair_degraded_summary()
        if threshold_full_sweep_active:
            if sweep_condensed_without_leaf:
                pass
            elif sweep_raw_drained or sweep_stop_reason == "active_target_reached":
                condensation_passes, sweep_stop_reason = self._run_threshold_sweep_maintenance(
                    target_tokens=sweep_target_tokens,
                    pass_budget=max(0, sweep_max_passes - leaf_passes - sweep_spent_calls),
                    deadline=sweep_deadline,
                    focus_topic=focus_topic,
                    allow_repair=not leaf_l3_this_call,
                    stop_reason=sweep_stop_reason,
                )
        else:
            self._maybe_condense(
                focus_topic=focus_topic,
                leaf_compacted_this_turn=True,
                force_overflow=force_overflow,
                critical_budget_pressure=critical_budget_pressure,
            )

        # Step 7: Assemble new active context
        self._refresh_raw_backlog_debt(
            working_messages,
            observed_tokens=observed_prompt_tokens,
        )
        leading_anchor_count = self._leading_anchor_count(working_messages)
        anchor_leading_count = self._leading_anchor_count(anchor_source_messages)
        self._pending_context_anchor_messages = anchor_source_messages[anchor_leading_count:]
        save_assembly = []
        try:
            compressed = self._assemble_context(
                working_messages[0] if leading_anchor_count else None,
                working_messages[leading_anchor_count:],
                assembly_cap_override=recovery_assembly_cap,
                **({"_save_assembly": save_assembly} if save_published else {}),
            )
        finally:
            self._pending_context_anchor_messages = None
        self.compression_count += 1
        self._last_compaction_duration_ms = (time.perf_counter() - _compress_started) * 1000.0
        logger.info(
            "LCM leaf compaction finished in %.1fms", self._last_compaction_duration_ms
        )
        self._last_compression_status = "compacted"
        self._last_compression_noop_reason = ""
        if recovery_assembly_cap is None:
            self._last_overflow_recovery_failed = False
        else:
            self._last_overflow_recovery_failed = count_messages_tokens(compressed) > recovery_assembly_cap
            if self._last_overflow_recovery_failed:
                logger.warning(
                    "LCM overflow recovery could not get under cap=%d after compaction; returning best-effort context (%d tokens)",
                    recovery_assembly_cap,
                    count_messages_tokens(compressed),
                )

        logger.info(
            "LCM compaction #%d: %d messages → %d (%d leaf pass%s, %d→%d tokens, %d DAG nodes%s)",
            self.compression_count,
            len(messages),
            len(compressed),
            leaf_passes,
            "es" if leaf_passes != 1 else "",
            count_messages_tokens(messages),
            count_messages_tokens(compressed),
            len(self._dag.get_session_nodes(self._session_id)),
            ", forced overflow recovery" if force_overflow else "",
        )

        # ── Active-context cleanup / tool-pair guardrail (same as _assemble_context) ──
        # compress() output is consumed directly by the main loop in some
        # edge cases (e.g. forced overflow recovery bypassing _assemble_context).
        compressed = self._sanitize_active_context_messages(compressed)
        # Reset cursor to the length of the compressed context so that
        # only messages appended *after* this point get ingested next time.
        self._ingest_cursor = len(compressed)
        self._ingest_cursor_needs_reconcile = False
        self._remember_session_end_compaction(
            save_evidence, compressed, save_published, save_assembly, native_save, save_leaf_inputs,
        )
        if threshold_full_sweep_active:
            total_passes = leaf_passes + condensation_passes
            duration_ms = (time.perf_counter() - _compress_started) * 1000.0
            final_stop_reason = sweep_stop_reason or "raw_prefix_drained"
            partial_stop_reasons = {
                "pass_budget_exhausted",
                "time_budget_exhausted",
                "leaf_summary_error",
                "condensation_error",
                "condensation_no_progress",
                "no_same_depth_condensation_group",
                "summary_routes_unavailable",
            }
            self._last_threshold_full_sweep = {
                "status": "partial" if final_stop_reason in partial_stop_reasons else "completed",
                "leaf_passes": leaf_passes,
                "condensation_passes": condensation_passes,
                "total_passes": total_passes,
                "duration_ms": round(duration_ms, 3),
                "tokens_before": self._last_threshold_full_sweep["tokens_before"],
                "tokens_after": count_messages_tokens(compressed),
                "summary_prefix_tokens_before": sweep_summary_prefix_before,
                "summary_prefix_tokens_after": self._summary_frontier_tokens(),
                "summary_prefix_target_tokens": sweep_target_tokens,
                "stop_reason": final_stop_reason,
                "budget_exhausted": final_stop_reason
                in {"pass_budget_exhausted", "time_budget_exhausted"},
                "max_passes": sweep_max_passes,
                "max_seconds": sweep_max_seconds,
                "min_call_seconds": sweep_min_call_seconds,
                "parallelism": sweep_parallelism,
                "active_target_tokens": sweep_active_target,
                "prefetch_submitted": prefetcher.submitted if prefetcher is not None else 0,
                "prefetch_discarded": prefetcher.discarded if prefetcher is not None else 0,
                "prefetch_wasted": sweep_spent_calls,
            }
            logger.info(
                "LCM threshold full sweep %s in %.1fs: %d leaf + %d condensation pass(es), "
                "%d→%d tokens, stop=%s (budget %d passes / %.0fs, parallelism %d)",
                self._last_threshold_full_sweep["status"],
                duration_ms / 1000.0,
                leaf_passes,
                condensation_passes,
                self._last_threshold_full_sweep["tokens_before"],
                self._last_threshold_full_sweep["tokens_after"],
                final_stop_reason,
                sweep_max_passes,
                sweep_max_seconds,
                sweep_parallelism,
            )
        self._write_generated_ignored_placeholder_hash_counts(
            self._generated_placeholder_digest_budget_for_active_replay(compressed)
        )
        self._write_generated_ignored_placeholder_hash_ordinals(
            self._generated_placeholder_digest_ordinals_for_active_replay(compressed)
        )
        record_successful_compaction = getattr(
            self,
            "_record_successful_compaction_telemetry",
            None,
        )
        if callable(record_successful_compaction):
            record_successful_compaction()

        return compressed
