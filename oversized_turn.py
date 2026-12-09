"""Split-input guard for a newest user turn that cannot fit the provider window.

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
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .tokens import count_message_tokens, count_messages_tokens

OVERSIZED_TURN_ERROR_CODE = "lcm_input_too_large"

# Minimum headroom kept inside the context window for this check only: room
# for the reply plus drift between the cl100k estimate and the provider's own
# tokenizer. ``reserve_tokens_floor`` raises it, never lowers it. Threshold and
# backlog compaction do not read this value. The minimum never takes more than
# a quarter of the window, which only matters below 64K (Hermes' smallest
# supported context); every real model gets the full 16K.
OVERSIZED_TURN_MIN_MARGIN_TOKENS = 16_000
_MIN_MARGIN_MAX_WINDOW_FRACTION = 4


# The host's ``current_tokens`` may describe the previous request, and its
# estimator differs from cl100k on every message, so the gap between it and
# the plugin's own count is not pure system-prompt/tool overhead. Trust at
# most this fraction of the budget from that gap. A clipped gap can only make
# the guard miss an edge case (the old behaviour); it can never turn a small
# message into a false "too big" error.
_HOST_OVERHEAD_MAX_BUDGET_FRACTION = 4


class OversizedTurnError(RuntimeError):
    """The newest user turn alone cannot fit the provider budget.

    ``str(error)`` is written for the person who sent the message, because a
    host that does not know this type shows the exception text as-is. The
    structured fields are for hosts and diagnostics.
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
    ) -> None:
        self.newest_turn_tokens = int(newest_turn_tokens)
        self.overhead_tokens = int(overhead_tokens)
        self.overhead_known = bool(overhead_known)
        self.reserve_tokens = int(reserve_tokens)
        self.context_length = int(context_length)
        self.provider_budget = int(provider_budget)
        self.request_tokens = self.newest_turn_tokens + self.overhead_tokens
        self.overage_tokens = self.request_tokens - self.provider_budget
        self.message_index = int(message_index)
        self.role = role
        self.store_id = store_id
        self.tokenizer = tokenizer
        super().__init__(user_message(self.overage_tokens))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "newest_turn_tokens": self.newest_turn_tokens,
            "overhead_tokens": self.overhead_tokens,
            "overhead_known": self.overhead_known,
            "reserve_tokens": self.reserve_tokens,
            "context_length": self.context_length,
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


def oversized_turn_margin(reserve_tokens_floor: int, context_length: int) -> int:
    """Headroom for the oversized-turn check: ``max(reserve, 16K)``.

    A reserve at or above the window is ignored, as the assembly cap ignores it.
    """
    reserve = int(reserve_tokens_floor or 0)
    if reserve >= context_length:
        reserve = 0
    minimum = min(
        OVERSIZED_TURN_MIN_MARGIN_TOKENS,
        context_length // _MIN_MARGIN_MAX_WINDOW_FRACTION,
    )
    return max(reserve, minimum)


def oversized_turn_provider_budget(
    *, context_length: int, reserve_tokens_floor: int
) -> Optional[int]:
    """Tokens one request may use, or ``None`` when the window is unknown.

    This is the provider window minus the margin. ``max_assembly_tokens`` is
    deliberately not applied: it is an operator's soft target for assembled
    context, and a turn that fits the provider but not that target is still
    sendable, so it keeps the existing best-effort overflow-recovery path.
    """
    if context_length <= 0:
        return None
    budget = context_length - oversized_turn_margin(reserve_tokens_floor, context_length)
    return max(1, budget)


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
    host_counted_messages: Optional[List[Dict[str, Any]]] = None,
    anchor_count: Optional[int] = None,
) -> Optional[OversizedTurnError]:
    """Return the error to raise when the newest user turn cannot fit.

    Only a list that ends with a user message is checked: that is the turn
    the host is about to send. Once a later message follows it, the turn is
    ordinary history and compaction may summarize it.

    Overhead is what must travel with that turn no matter how much history is
    compacted: the engine's non-compactable leading anchors (``anchor_count``,
    the leading system message by default), plus whatever the host
    counted in ``current_tokens`` beyond the listed messages (its system
    prompt and tool schemas), capped at a quarter of the budget. Without a
    host figure only the listed system messages are known, and
    ``overhead_known`` is False.

    ``messages`` is what will actually be sent (the replay-safe view after
    ingest cleanup, e.g. ignored notices replaced by placeholders).
    ``host_counted_messages`` is the list the host measured for
    ``current_tokens``; the host-only gap is taken against it, so content the
    cleanup removed is not added back as overhead. It defaults to
    ``messages``.
    """
    if not messages:
        return None
    newest = messages[-1]
    if not isinstance(newest, dict) or newest.get("role") != "user":
        return None
    budget = oversized_turn_provider_budget(
        context_length=context_length,
        reserve_tokens_floor=reserve_tokens_floor,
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
    overhead_known = False
    if current_tokens is not None and current_tokens > 0:
        overhead_known = True
        counted = messages if host_counted_messages is None else host_counted_messages
        host_gap = min(
            max(0, int(current_tokens) - count_messages_tokens(counted)),
            budget // _HOST_OVERHEAD_MAX_BUDGET_FRACTION,
        )
    overhead = listed_overhead + host_gap
    if newest_tokens + overhead <= budget:
        return None
    return OversizedTurnError(
        newest_turn_tokens=newest_tokens,
        overhead_tokens=overhead,
        overhead_known=overhead_known,
        reserve_tokens=oversized_turn_margin(reserve_tokens_floor, context_length),
        context_length=context_length,
        provider_budget=budget,
        message_index=len(messages) - 1,
        tokenizer=tokenizer,
    )
