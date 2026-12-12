"""Split-input guard for a newest user turn that cannot fit the provider budget.

Compaction can shrink history, but by design it never shrinks the current user
turn: the fresh tail always keeps the newest message and ingest keeps the
current user text live. When that one turn, plus the request overhead it must
travel with, is larger than the provider budget, no amount of compaction can
produce a sendable request. ``compress()`` then raises
:class:`OversizedTurnError` instead of returning a best-effort context that is
still over the limit.

The user's text is never truncated or rewritten here. Ingest has already
stored the raw row (or its byte-exact externalized payload) before the check
runs, and the input list is not mutated.

Budget (design t_ea8b5929, decision comment 143)::

    margin          = max(reserve_tokens_floor, 16000)
    provider_budget = context_length - margin
    provider_budget = min(provider_budget, max_assembly_tokens)   # when set

The margin is used inside this check only; threshold and backlog compaction do
not read it. When ``context_length`` is unknown the guard cannot refuse
anything. When the margin leaves no positive budget (a window of 16K or less,
or a reserve at/above the window) the configuration is reported as invalid and
the guard falls back to the physical window: a turn that needs more than the
whole window is still refused. Both states show in
:func:`oversized_turn_guard_state` and ``lcm_status``.

Host overhead (system prompt, tool schemas) the plugin cannot see is not
charged (Kosta's option A of the round-three provenance decision, applied
strictly after round four). Hermes' ``current_tokens`` is not always a plain
estimate: it is often real provider usage from the previous response plus a
rough estimate of what was appended since, sometimes floored at that usage or
built from a provider-native projection of the transcript. ``current_tokens``
minus an estimate of the messages is then a mix of fixed overhead and drift on
compactable history that no subtraction can separate. Comparing figures does
not help either: two usage anchors over the same old history keep the same
drift, so a repeated gap is not evidence of fixed overhead.

The plugin API offers no per-request source that attributes the host's
overhead before the compaction decision: ``compress()`` and
``should_compress()`` get only the figure; ``select_context()`` sees the
request messages but not the tool schemas, and the host ignores its
exceptions (fail-open); ``pre_api_request`` reports a system prompt and a
size-capped request body, but only after compaction and for the request
already being sent. So the guard charges only what it can
attribute itself (the leading system message in the list it is given) plus
the newest turn. Hermes passes its system prompt to ``compress()`` separately
and never sends tool schemas to the engine, so under Hermes this is in
practice the newest turn alone. The gap is reported as ``observed_host_gap_tokens`` for
diagnostics, ``host_gap_tokens`` (the charged part) stays 0, and
``overhead_known`` is False. A turn that
fits only without the host's system prompt and tools reaches the provider,
which rejects it with its own overflow error.
"""

from __future__ import annotations

import logging
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

from .tokens import count_message_tokens, count_messages_tokens

logger = logging.getLogger(__name__)

OVERSIZED_TURN_ERROR_CODE = "lcm_input_too_large"

# Minimum headroom kept inside the context window for this check only: room
# for the reply plus drift between the cl100k estimate and the provider's own
# tokenizer on what must be sent. ``reserve_tokens_floor`` raises it, never
# lowers it.
OVERSIZED_TURN_MIN_MARGIN_TOKENS = 16_000

# Where the overhead figure came from. Only ``listed`` overhead (the leading
# anchors in the message list) is ever charged.
OVERHEAD_SOURCE_LISTED = "listed"
# The host figure left a gap the plugin cannot attribute: reported, not charged.
OVERHEAD_SOURCE_UNVERIFIED = "listed;host_gap_unverified"

HOST_ESTIMATOR = "host_estimator"
PLUGIN_ESTIMATOR = "plugin_estimator"

GUARD_REASON_ACTIVE = "active"
GUARD_REASON_UNKNOWN_WINDOW = "context_length_unknown"
GUARD_REASON_NO_BUDGET = "margin_leaves_no_budget"


class OversizedTurnError(RuntimeError):
    """The newest user turn alone cannot fit the provider budget.

    ``str(error)`` is written for the person who sent the message. Hermes'
    local clients (CLI, TUI, desktop) show it; Hermes' chat gateway currently
    classifies unknown exceptions as a generic failure and shows its own
    generic reply instead. Hosts that want the specific text match the stable
    ``code`` (``lcm_input_too_large``) without importing the plugin. The
    structured fields are for hosts and diagnostics.

    Import path: ``hermes_lcm.errors.OversizedTurnError`` (also available
    from ``hermes_lcm.oversized_turn``).
    """

    code = OVERSIZED_TURN_ERROR_CODE

    def __init__(
        self,
        *,
        newest_turn_tokens: int,
        overhead_tokens: int,
        overhead_known: bool,
        reserve_tokens: int,
        context_length: int,
        provider_budget: int,
        message_index: int,
        role: str = "user",
        store_id: Optional[int] = None,
        tokenizer: str = "estimate",
        listed_overhead_tokens: Optional[int] = None,
        host_gap_tokens: int = 0,
        overhead_source: str = OVERHEAD_SOURCE_LISTED,
        max_assembly_tokens: int = 0,
        budget_basis: str = GUARD_REASON_ACTIVE,
        observed_host_gap_tokens: int = 0,
    ) -> None:
        self.newest_turn_tokens = int(newest_turn_tokens)
        self.overhead_tokens = int(overhead_tokens)
        self.overhead_known = bool(overhead_known)
        self.reserve_tokens = int(reserve_tokens)
        self.context_length = int(context_length)
        self.provider_budget = int(provider_budget)
        self.max_assembly_tokens = int(max_assembly_tokens or 0)
        self.request_tokens = self.newest_turn_tokens + self.overhead_tokens
        self.overage_tokens = self.request_tokens - self.provider_budget
        self.message_index = int(message_index)
        self.role = role
        self.store_id = store_id
        self.tokenizer = tokenizer
        self.listed_overhead_tokens = int(
            self.overhead_tokens if listed_overhead_tokens is None else listed_overhead_tokens
        )
        self.host_gap_tokens = int(host_gap_tokens)
        self.overhead_source = overhead_source
        self.budget_basis = budget_basis
        self.observed_host_gap_tokens = int(observed_host_gap_tokens)
        super().__init__(user_message(self.overage_tokens))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "newest_turn_tokens": self.newest_turn_tokens,
            "overhead_tokens": self.overhead_tokens,
            "overhead_known": self.overhead_known,
            "overhead_source": self.overhead_source,
            "listed_overhead_tokens": self.listed_overhead_tokens,
            "host_gap_tokens": self.host_gap_tokens,
            "observed_host_gap_tokens": self.observed_host_gap_tokens,
            "overhead_alone_exceeds_budget": self.overhead_tokens >= self.provider_budget,
            "budget_basis": self.budget_basis,
            "reserve_tokens": self.reserve_tokens,
            "context_length": self.context_length,
            "max_assembly_tokens": self.max_assembly_tokens,
            "provider_budget": self.provider_budget,
            "request_tokens": self.request_tokens,
            "overage_tokens": self.overage_tokens,
            "message_index": self.message_index,
            "role": self.role,
            "store_id": self.store_id,
            "tokenizer": self.tokenizer,
        }


def user_message(overage_tokens: int) -> str:
    return (
        f"Your message is too big for this chat ({overage_tokens:,} tokens over). "
        "Split it into parts or send it as a file."
    )


def oversized_turn_margin(reserve_tokens_floor: int) -> int:
    """Headroom for the oversized-turn check: ``max(reserve_tokens_floor, 16000)``."""
    return max(int(reserve_tokens_floor or 0), OVERSIZED_TURN_MIN_MARGIN_TOKENS)


def oversized_turn_guard_state(
    *,
    context_length: int,
    reserve_tokens_floor: int,
    max_assembly_tokens: int = 0,
) -> Dict[str, Any]:
    """The budget the guard compares against, and why.

    ``reason`` is ``active`` for the recorded formula. With a known window
    whose margin leaves no positive budget it is ``margin_leaves_no_budget``:
    the configuration cannot be honoured, so the guard falls back to the
    physical window (``provider_budget == context_length``, still capped by
    ``max_assembly_tokens``) and keeps refusing anything larger than that.
    ``configured_budget`` keeps the formula's own (zero or negative) value.
    Only an unknown window disables the guard.
    """
    context_length = int(context_length or 0)
    max_assembly = max(0, int(max_assembly_tokens or 0))
    margin = oversized_turn_margin(reserve_tokens_floor)
    state: Dict[str, Any] = {
        "enabled": False,
        "reason": GUARD_REASON_UNKNOWN_WINDOW,
        "context_length": context_length,
        "reserve_tokens_floor": int(reserve_tokens_floor or 0),
        "margin_tokens": margin,
        "max_assembly_tokens": max_assembly,
        "configured_budget": None,
        "provider_budget": None,
    }
    if context_length <= 0:
        return state
    window_budget = context_length - margin
    state["configured_budget"] = window_budget
    if window_budget > 0:
        reason, base = GUARD_REASON_ACTIVE, window_budget
    else:
        reason, base = GUARD_REASON_NO_BUDGET, context_length
    budget = min(base, max_assembly) if max_assembly > 0 else base
    state.update(enabled=True, reason=reason, provider_budget=budget)
    return state


def oversized_turn_provider_budget(
    *, context_length: int, reserve_tokens_floor: int, max_assembly_tokens: int = 0
) -> Optional[int]:
    """Tokens one request may use, or ``None`` when the window is unknown.

    ``context_length - max(reserve_tokens_floor, 16000)``, then
    ``min(..., max_assembly_tokens)`` when that cap is set. When the margin
    leaves nothing, the physical window (see :func:`oversized_turn_guard_state`).
    """
    state = oversized_turn_guard_state(
        context_length=context_length,
        reserve_tokens_floor=reserve_tokens_floor,
        max_assembly_tokens=max_assembly_tokens,
    )
    return state["provider_budget"] if state["enabled"] else None


# --- Host estimator ---------------------------------------------------------
#
# The observed host gap is measured with Hermes' own
# ``estimate_messages_tokens_rough`` when it is importable, so the diagnostic
# figure carries no plugin-vs-host estimator drift on the messages. It still
# carries drift between real provider usage and that estimate whenever the
# figure is usage-anchored, which is why it is never charged. Outside Hermes,
# or on a host without that function, the plugin's counter stands in.

_HOST_ESTIMATOR_MODULE = "agent.model_metadata"
_HOST_ESTIMATOR_FUNCTION = "estimate_messages_tokens_rough"
_host_estimator_import_attempted = False


def _resolve_host_messages_estimator() -> Optional[Callable[[List[Dict[str, Any]]], int]]:
    global _host_estimator_import_attempted
    mod = sys.modules.get(_HOST_ESTIMATOR_MODULE)
    if mod is None and not _host_estimator_import_attempted:
        _host_estimator_import_attempted = True
        try:
            import importlib

            mod = importlib.import_module(_HOST_ESTIMATOR_MODULE)
        except Exception:
            mod = None
    fn = getattr(mod, _HOST_ESTIMATOR_FUNCTION, None) if mod is not None else None
    return fn if callable(fn) else None


def host_messages_tokens(messages: List[Dict[str, Any]]) -> Tuple[int, str]:
    """``(tokens, estimator)`` for ``messages`` as the host's estimator counts them."""
    fn = _resolve_host_messages_estimator()
    if fn is not None:
        try:
            value = fn(list(messages))
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value, HOST_ESTIMATOR
        except Exception:
            logger.debug("LCM could not use the host token estimator", exc_info=True)
    return count_messages_tokens(messages), PLUGIN_ESTIMATOR


def host_overhead_gap(
    host_counted_messages: List[Dict[str, Any]], current_tokens: int
) -> Tuple[int, str]:
    """``current_tokens`` minus the host's estimate of its messages.

    For a plain host estimate this is exactly the system prompt and tool
    schemas. For a usage-anchored figure it also carries the difference
    between real usage and the estimate of older history, and the plugin
    cannot tell which case it has, so it is diagnostic only.
    """
    counted, estimator = host_messages_tokens(host_counted_messages)
    return max(0, int(current_tokens) - counted), estimator


def default_anchor_count(messages: List[Dict[str, Any]]) -> int:
    """Mirror of ``LCMEngine._leading_anchor_count``: only a leading system message."""
    first = messages[0] if messages else None
    return 1 if isinstance(first, dict) and first.get("role") == "system" else 0


def find_oversized_newest_turn(
    messages: List[Dict[str, Any]],
    *,
    current_tokens: Optional[int],
    context_length: int,
    reserve_tokens_floor: int,
    tokenizer: str,
    max_assembly_tokens: int = 0,
    host_counted_messages: Optional[List[Dict[str, Any]]] = None,
    anchor_count: Optional[int] = None,
    host_counted_tokens: Optional[Tuple[int, str]] = None,
) -> Optional[OversizedTurnError]:
    """Return the error to raise when the newest user turn cannot fit.

    Only a list that ends with a user message is checked: that is the turn
    the host is about to send. Once a later message follows it, the turn is
    ordinary history and compaction may summarize it.

    Overhead is what must travel with that turn no matter how much history is
    compacted:

    * the engine's non-compactable leading anchors (``anchor_count``; the
      leading system message by default), counted with the plugin's tokenizer.

    What the host counted in ``current_tokens`` beyond its messages (its
    system prompt and tool schemas, or drift on usage-anchored history) is
    measured with the host's own estimator and reported as
    ``observed_host_gap_tokens``, never charged: the plugin has no source that
    attributes it (see the module docstring). ``overhead_known`` is therefore
    always False: the host's own overhead is never known to the plugin. The same rule applies when the budget falls
    back to the physical window. ``messages`` is what will actually be sent (the replay-safe view
    after ingest cleanup); ``host_counted_messages`` is the list the host
    measured for ``current_tokens`` and defaults to ``messages``;
    ``host_counted_tokens`` is that list's ``host_messages_tokens`` result when
    only its size was kept.
    """
    if not messages:
        return None
    newest = messages[-1]
    if not isinstance(newest, dict) or newest.get("role") != "user":
        return None
    state = oversized_turn_guard_state(
        context_length=context_length,
        reserve_tokens_floor=reserve_tokens_floor,
        max_assembly_tokens=max_assembly_tokens,
    )
    if not state["enabled"]:
        return None
    budget = int(state["provider_budget"])
    newest_tokens = count_message_tokens(newest)
    # Only messages the engine never compacts are overhead: by default the
    # leading system message (``LCMEngine._leading_anchor_count``). Later
    # system notices and developer messages are history that compaction may
    # summarize.
    if anchor_count is None:
        anchor_count = default_anchor_count(messages)
    anchor_count = max(0, min(int(anchor_count), len(messages) - 1))
    listed_overhead = sum(
        count_message_tokens(msg) for msg in messages[:anchor_count] if isinstance(msg, dict)
    )
    observed_gap = 0
    source = OVERHEAD_SOURCE_LISTED
    if current_tokens is not None and current_tokens > 0:
        if host_counted_tokens is not None:
            counted_tokens = int(host_counted_tokens[0])
        else:
            counted = messages if host_counted_messages is None else host_counted_messages
            counted_tokens, _estimator = host_messages_tokens(counted)
        observed_gap = max(0, int(current_tokens) - counted_tokens)
        if observed_gap > 0:
            source = OVERHEAD_SOURCE_UNVERIFIED
    # Only the listed anchors are charged. Whatever the host adds (system
    # prompt, tool schemas) is never attributable from here: a zero or
    # positive gap may equally be usage drift on compactable history. So the
    # full request overhead is never known to the plugin.
    overhead = listed_overhead
    if newest_tokens + overhead <= budget:
        return None
    return OversizedTurnError(
        newest_turn_tokens=newest_tokens,
        overhead_tokens=overhead,
        overhead_known=False,
        reserve_tokens=oversized_turn_margin(reserve_tokens_floor),
        context_length=context_length,
        provider_budget=budget,
        message_index=len(messages) - 1,
        tokenizer=tokenizer,
        listed_overhead_tokens=listed_overhead,
        overhead_source=source,
        max_assembly_tokens=max_assembly_tokens,
        budget_basis=state["reason"],
        observed_host_gap_tokens=observed_gap,
    )