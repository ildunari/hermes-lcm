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
not read it. When ``context_length`` is unknown, or the margin leaves no
positive budget (a window of 16K or less, or a reserve at/above the window),
the recorded formula has no usable budget. The guard then does not refuse
anything and reports why through :func:`oversized_turn_guard_state` and
``lcm_status``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .tokens import count_message_tokens, count_messages_tokens

OVERSIZED_TURN_ERROR_CODE = "lcm_input_too_large"

# Minimum headroom kept inside the context window for this check only: room
# for the reply plus drift between the cl100k estimate and the provider's own
# tokenizer on what must be sent. ``reserve_tokens_floor`` raises it, never
# lowers it.
OVERSIZED_TURN_MIN_MARGIN_TOKENS = 16_000

# The host's ``current_tokens`` comes from its own estimator (or a provider
# usage anchor), which counts every message differently from cl100k. The gap
# between it and the plugin's count therefore mixes real fixed overhead (system
# prompt, tool schemas) with estimator drift on the messages the host counted.
# Drift on compactable history is not fixed overhead: compaction can remove
# that history. Up to this fraction of the compactable history the host
# counted is attributed to drift rather than to fixed overhead. Drift on the
# newest turn and the anchors is covered by the margin instead, because those
# must be sent. As history compacts this allowance shrinks, so a turn it lets
# through is caught on the host's next compaction pass.
HOST_ESTIMATE_HISTORY_DRIFT_DIVISOR = 4

OVERHEAD_SOURCE_LISTED = "listed"
OVERHEAD_SOURCE_HOST_ESTIMATE = "listed+host_estimate"
OVERHEAD_SOURCE_HOST_REJECTED = "listed;host_estimate_rejected"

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
        history_drift_allowance_tokens: int = 0,
        overhead_source: str = OVERHEAD_SOURCE_LISTED,
        max_assembly_tokens: int = 0,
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
        self.history_drift_allowance_tokens = int(history_drift_allowance_tokens)
        self.overhead_source = overhead_source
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
            "history_drift_allowance_tokens": self.history_drift_allowance_tokens,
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
    """The recorded budget and whether the guard can refuse with it.

    ``enabled`` is False, with a ``reason``, when the window is unknown or the
    margin leaves no positive budget (the recorded formula is undefined there).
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
        "provider_budget": None,
    }
    if context_length <= 0:
        return state
    window_budget = context_length - margin
    if window_budget <= 0:
        state["reason"] = GUARD_REASON_NO_BUDGET
        state["provider_budget"] = window_budget
        return state
    budget = min(window_budget, max_assembly) if max_assembly > 0 else window_budget
    state.update(enabled=True, reason=GUARD_REASON_ACTIVE, provider_budget=budget)
    return state


def oversized_turn_provider_budget(
    *, context_length: int, reserve_tokens_floor: int, max_assembly_tokens: int = 0
) -> Optional[int]:
    """Tokens one request may use, or ``None`` when the guard cannot evaluate.

    ``context_length - max(reserve_tokens_floor, 16000)``, then
    ``min(..., max_assembly_tokens)`` when that cap is set.
    """
    state = oversized_turn_guard_state(
        context_length=context_length,
        reserve_tokens_floor=reserve_tokens_floor,
        max_assembly_tokens=max_assembly_tokens,
    )
    return state["provider_budget"] if state["enabled"] else None


def default_anchor_count(messages: List[Dict[str, Any]]) -> int:
    """Mirror of ``LCMEngine._leading_anchor_count``: only a leading system message."""
    first = messages[0] if messages else None
    return 1 if isinstance(first, dict) and first.get("role") == "system" else 0


def _host_overhead(
    counted: List[Dict[str, Any]],
    *,
    current_tokens: int,
    anchor_count: int,
) -> tuple[int, int]:
    """Return ``(host_gap, history_drift_allowance)`` for the host's figure.

    ``host_gap`` is what the host counted beyond the listed messages.
    ``history_drift_allowance`` is the share of that gap attributed to
    estimator drift on compactable history (everything between the anchors
    and the newest message).
    """
    counted_tokens = count_messages_tokens(counted)
    host_gap = max(0, int(current_tokens) - counted_tokens)
    if not counted:
        return host_gap, 0
    anchors = max(0, min(anchor_count, len(counted) - 1))
    fixed = sum(
        count_message_tokens(msg) for msg in counted[:anchors] if isinstance(msg, dict)
    )
    newest = counted[-1]
    if isinstance(newest, dict):
        fixed += count_message_tokens(newest)
    history = max(0, counted_tokens - fixed)
    allowance = -(-history // HOST_ESTIMATE_HISTORY_DRIFT_DIVISOR)  # ceil
    return host_gap, min(host_gap, allowance)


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
) -> Optional[OversizedTurnError]:
    """Return the error to raise when the newest user turn cannot fit.

    Only a list that ends with a user message is checked: that is the turn
    the host is about to send. Once a later message follows it, the turn is
    ordinary history and compaction may summarize it.

    Overhead is what must travel with that turn no matter how much history is
    compacted:

    * the engine's non-compactable leading anchors (``anchor_count``; the
      leading system message by default), counted with the plugin's tokenizer;
    * what the host counted in ``current_tokens`` beyond the listed messages
      (its system prompt and tool schemas), minus an allowance for estimator
      drift on compactable history the host counted (see
      ``HOST_ESTIMATE_HISTORY_DRIFT_DIVISOR``). Nothing else is clipped.

    If that fixed overhead alone leaves no room in the budget, no message the
    user could send would fit, so the host figure is not evidence about this
    turn (typically a stale or mismatched estimate). It is then not charged,
    and ``overhead_source`` says so; the request keeps the existing overflow
    path. Without a host figure only the anchors are known and
    ``overhead_known`` is False.

    ``messages`` is what will actually be sent (the replay-safe view after
    ingest cleanup, e.g. ignored notices replaced by placeholders).
    ``host_counted_messages`` is the list the host measured for
    ``current_tokens``; the host-only gap and the history allowance are taken
    against it, so content the cleanup removed is not added back as overhead.
    It defaults to ``messages``.
    """
    if not messages:
        return None
    newest = messages[-1]
    if not isinstance(newest, dict) or newest.get("role") != "user":
        return None
    budget = oversized_turn_provider_budget(
        context_length=context_length,
        reserve_tokens_floor=reserve_tokens_floor,
        max_assembly_tokens=max_assembly_tokens,
    )
    if budget is None:
        return None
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
    drift_allowance = 0
    host_overhead = 0
    overhead_known = False
    source = OVERHEAD_SOURCE_LISTED
    if current_tokens is not None and current_tokens > 0:
        counted = messages if host_counted_messages is None else host_counted_messages
        host_gap, drift_allowance = _host_overhead(
            counted, current_tokens=int(current_tokens), anchor_count=anchor_count
        )
        host_overhead = host_gap - drift_allowance
        if listed_overhead + host_overhead >= budget:
            host_overhead = 0
            source = OVERHEAD_SOURCE_HOST_REJECTED
        else:
            overhead_known = True
            source = OVERHEAD_SOURCE_HOST_ESTIMATE
    overhead = listed_overhead + host_overhead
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
        history_drift_allowance_tokens=drift_allowance,
        overhead_source=source,
        max_assembly_tokens=max_assembly_tokens,
    )
