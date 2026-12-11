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

Host overhead (system prompt, tool schemas) is charged only when it is
proven (Kosta chose this, option A of the round-three provenance decision).
Hermes' ``current_tokens`` is not always a plain estimate: it is often real
provider usage from the previous response plus a rough estimate of what was
appended since, sometimes floored at that usage or built from a
provider-native projection of the transcript. ``current_tokens`` minus an
estimate of the messages is then a mix of fixed overhead and history drift
that no subtraction can separate, and the plugin cannot see the host's tool
schemas or which formula produced the figure. :class:`HostOverheadEvidence`
proves the overhead from the figures themselves; until it has, the turn is
checked with only the overhead the plugin can see (the leading system
message) and ``overhead_known`` is False. A turn that is really too big then
reaches the provider, which rejects it with its own overflow error.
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

# Where the overhead figure came from. ``host_estimator`` means the gap was
# measured with Hermes' own ``estimate_messages_tokens_rough`` (the estimator
# behind ``current_tokens``); ``plugin_estimator`` means Hermes' estimator was
# not importable and the plugin's counter stood in for it.
OVERHEAD_SOURCE_LISTED = "listed"
OVERHEAD_SOURCE_HOST_ESTIMATOR = "listed+host_gap(host_estimator)"
OVERHEAD_SOURCE_PLUGIN_ESTIMATOR = "listed+host_gap(plugin_estimator)"
# The host figure left a gap, but no fixed overhead is proven yet: not charged.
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
# Hermes computes ``current_tokens`` as its own rough request estimate:
# ``estimate_messages_tokens_rough`` over the messages, plus the system prompt
# and the tool schemas (or a provider usage anchor plus that estimator over the
# messages added since). Measuring the messages with that same estimator makes
# ``current_tokens - estimate(messages)`` exactly the part of the request the
# plugin cannot see, with no estimator drift on history mixed in. Outside
# Hermes, or on a host without that function, the plugin's counter stands in.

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
    between real usage and the estimate of older history, so on its own it
    proves nothing; see :class:`HostOverheadEvidence`.
    """
    counted, estimator = host_messages_tokens(host_counted_messages)
    return max(0, int(current_tokens) - counted), estimator


class HostOverheadEvidence:
    """Proves when part of a host figure is fixed overhead.

    A plain host estimate is ``estimate(messages) + estimate(system prompt) +
    estimate(tool schemas)``, so ``figure - estimate(messages)`` (the gap) is
    the same number for every message list. A usage-anchored figure is real
    prompt + completion tokens from the latest provider response plus an
    estimate of the messages appended since. Its gap is also constant while
    that one anchor prices a growing list (a retry, a tool loop), but it moves
    whenever a new provider response re-anchors it, because real tokens and
    the estimate of the history differ.

    So a gap is proven only when the same gap was seen for two message lists
    of different size *and* in two different usage epochs (a provider response
    with real usage in between). The proven gap is the host's own estimate of
    its system prompt and tool schemas, which travel with every request, so it
    is then charged in full: a later figure whose gap is larger (history the
    anchor counts as more tokens than the estimate) cannot raise the charge,
    and one whose gap is smaller cannot lower it. Without proof nothing is
    charged.

    A different gap proven later replaces the earlier one. The proof is reset
    with the session counters and on a model switch (the system prompt and
    tool set can change there). Nothing is persisted.
    """

    MAX_KEYS = 32
    MAX_PER_KEY = 4

    def __init__(self) -> None:
        self._seen: Dict[Tuple[str, int], List[Tuple[int, int]]] = {}
        self.proven: Optional[Tuple[str, int]] = None

    def observe(self, gap: int, counted_tokens: int, estimator: str, usage_epoch: int) -> None:
        """Record one ``(figure, message list)`` pair seen in ``usage_epoch``."""
        gap = int(gap)
        if gap <= 0:
            return
        key = (str(estimator), gap)
        sample = (int(counted_tokens), int(usage_epoch))
        samples = self._seen.get(key)
        if samples is None:
            if len(self._seen) >= self.MAX_KEYS:
                self._seen.pop(next(iter(self._seen)))
            samples = self._seen[key] = []
        if any(c != sample[0] and e != sample[1] for c, e in samples):
            self.proven = key
        if sample not in samples and len(samples) < self.MAX_PER_KEY:
            samples.append(sample)

    def charge(self, estimator: str) -> int:
        """Proven fixed overhead for figures from ``estimator`` (0 if none)."""
        if self.proven is None or self.proven[0] != str(estimator):
            return 0
        return self.proven[1]

    def proven_tokens(self) -> Optional[int]:
        return self.proven[1] if self.proven else None

    def reset(self) -> None:
        self._seen.clear()
        self.proven = None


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
    host_overhead_evidence: Optional[HostOverheadEvidence] = None,
    usage_epoch: int = 0,
) -> Optional[OversizedTurnError]:
    """Return the error to raise when the newest user turn cannot fit.

    Only a list that ends with a user message is checked: that is the turn
    the host is about to send. Once a later message follows it, the turn is
    ordinary history and compaction may summarize it.

    Overhead is what must travel with that turn no matter how much history is
    compacted:

    * the engine's non-compactable leading anchors (``anchor_count``; the
      leading system message by default), counted with the plugin's tokenizer;
    * what the host counted in ``current_tokens`` beyond its messages (its
      system prompt and tool schemas), measured with the host's own estimator
      (:func:`host_overhead_gap`), charged only once ``host_overhead_evidence``
      has proven it fixed overhead (``usage_epoch`` counts provider responses
      with real usage). The proven value is charged, not this figure's own
      gap, which is reported as ``observed_host_gap_tokens``.

    The same rule applies when the budget falls back to the physical window.
    Without a proven host gap only the anchors are known and
    ``overhead_known`` is False. ``messages`` is what will actually be sent (the replay-safe view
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
    host_gap = 0
    observed_gap = 0
    overhead_known = False
    source = OVERHEAD_SOURCE_LISTED
    if current_tokens is not None and current_tokens > 0:
        # The physical-window fallback (``margin_leaves_no_budget``) prices
        # the same request, so it charges the same proven overhead.
        if host_counted_tokens is not None:
            counted_tokens, estimator = host_counted_tokens
            counted_tokens = int(counted_tokens)
        else:
            counted = messages if host_counted_messages is None else host_counted_messages
            counted_tokens, estimator = host_messages_tokens(counted)
        observed_gap = max(0, int(current_tokens) - counted_tokens)
        if host_overhead_evidence is not None:
            host_overhead_evidence.observe(observed_gap, counted_tokens, estimator, usage_epoch)
            host_gap = host_overhead_evidence.charge(estimator)
        if host_gap > 0:
            overhead_known = True
            source = (
                OVERHEAD_SOURCE_HOST_ESTIMATOR
                if estimator == HOST_ESTIMATOR
                else OVERHEAD_SOURCE_PLUGIN_ESTIMATOR
            )
        elif observed_gap > 0:
            source = OVERHEAD_SOURCE_UNVERIFIED
    overhead = listed_overhead + host_gap
    if newest_tokens + overhead <= budget:
        return None
    return OversizedTurnError(
        newest_turn_tokens=newest_tokens,
        overhead_tokens=overhead,
        overhead_known=overhead_known,
        reserve_tokens=oversized_turn_margin(reserve_tokens_floor),
        context_length=context_length,
        provider_budget=budget,
        message_index=len(messages) - 1,
        tokenizer=tokenizer,
        listed_overhead_tokens=listed_overhead,
        host_gap_tokens=host_gap,
        overhead_source=source,
        max_assembly_tokens=max_assembly_tokens,
        budget_basis=state["reason"],
        observed_host_gap_tokens=observed_gap,
    )