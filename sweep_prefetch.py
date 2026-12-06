"""Concurrent leaf-summary prefetch for the threshold full sweep.

A threshold full sweep summarizes a run of independent raw chunks, oldest
first. Each summary call is slow (tens of seconds on a hosted model) while the
chunks themselves do not depend on each other, so the sweep can summarize the
next few chunks concurrently and still persist nodes strictly in order.

The prefetcher only plans and runs summary calls. It never writes the DAG,
the store or the frontier marker: the sweep consumes results one at a time on
its own thread, in chunk order, exactly as it would after an inline call.

Chunk boundaries are fixed when a chunk is planned. When the sweep asks for the
chunk that starts at its oldest eligible message, the prefetcher hands back the
planned chunk if it still lines up (same message objects), so the sweep does
not re-select a different boundary and waste the call. A plan that no longer
lines up (an adaptive rescue consumed only a prefix, or the backlog changed)
is dropped and its result ignored; new chunks are cut so they never overlap a
chunk that is still planned.

Worker threads do not inherit the host's per-thread auxiliary scope (progress
hook, stream deadline, explicit-cancel check) or context variables. Both are
captured on the sweep thread at submit time and installed in the worker, so a
streamed summary still feeds the host's liveness tracking and an explicit host
cancel still stops it.
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

Message = Dict[str, Any]


@dataclass
class PlannedChunk:
    chunk: List[Message]
    future: Optional[Future] = None
    ids: tuple[int, ...] = field(default=())
    # Identity of the messages the running summary was asked to summarize.
    input_ids: tuple[int, ...] = field(default=())

    def __post_init__(self) -> None:
        if not self.ids:
            self.ids = tuple(id(message) for message in self.chunk)


def _capture_host_aux_scope() -> Callable[[], contextlib.AbstractContextManager]:
    """Capture this thread's Hermes auxiliary scope for replay on a worker.

    Best effort: an older host without these hooks gets a no-op scope.
    """
    try:
        aux = importlib.import_module("agent.auxiliary_client")
    except Exception:
        return contextlib.nullcontext

    progress = getattr(getattr(aux, "_aux_progress", None), "hook", None)
    deadline = getattr(getattr(aux, "_aux_stream_deadline", None), "value", None)
    protection = getattr(aux, "_aux_interrupt_protection", None)
    protected = bool(getattr(protection, "active", False))
    cancel_check = getattr(protection, "cancel_check", None)
    cancel_event = getattr(protection, "cancel_event", None)
    reading_hook = None
    reading_scope = None
    with contextlib.suppress(Exception):
        lpp = importlib.import_module("agent.local_prompt_progress")
        reading_hook = lpp.current_prompt_reading_hook()
        reading_scope = lpp.prompt_reading_hook

    @contextlib.contextmanager
    def scope() -> Iterator[None]:
        with contextlib.ExitStack() as stack:
            with contextlib.suppress(Exception):
                if callable(getattr(aux, "aux_progress_hook", None)):
                    stack.enter_context(aux.aux_progress_hook(progress))
                if callable(getattr(aux, "aux_stream_deadline", None)):
                    stack.enter_context(aux.aux_stream_deadline(deadline))
                if callable(getattr(aux, "aux_interrupt_protection", None)) and (
                    protected or cancel_check is not None or cancel_event is not None
                ):
                    stack.enter_context(
                        aux.aux_interrupt_protection(
                            protected,
                            cancel_check=cancel_check,
                            cancel_event=cancel_event,
                        )
                    )
                if reading_scope is not None:
                    stack.enter_context(reading_scope(reading_hook))
            yield

    return scope


class LeafSummaryPrefetcher:
    """Plan upcoming leaf chunks and summarize them on a small thread pool."""

    def __init__(
        self,
        *,
        workers: int,
        summarize: Callable[[List[Message]], Any],
    ) -> None:
        self._workers = max(1, int(workers))
        self._summarize = summarize
        self._executor = ThreadPoolExecutor(
            max_workers=self._workers,
            thread_name_prefix="lcm-sweep-leaf",
        )
        self._plan: dict[int, PlannedChunk] = {}
        self._lock = threading.Lock()
        self.submitted = 0
        self.discarded = 0

    # -- planning -----------------------------------------------------------

    def _matches(self, planned: PlannedChunk, candidates: List[Message], start: int) -> bool:
        end = start + len(planned.ids)
        if end > len(candidates):
            return False
        return all(id(candidates[start + i]) == ident for i, ident in enumerate(planned.ids))

    def _drop(self, key: int) -> None:
        planned = self._plan.pop(key, None)
        if planned is not None and planned.future is not None:
            planned.future.cancel()
            self.discarded += 1

    def plan(
        self,
        candidates: List[Message],
        *,
        select: Callable[[List[Message]], List[Message]],
        prepare: Callable[[List[Message]], Optional[tuple[tuple[int, ...], Any]]],
        max_chunks: int,
        can_submit: Callable[[], bool],
        keep_planning: Callable[[List[List[Message]]], bool] = lambda planned: True,
    ) -> List[Message]:
        """Return the chunk starting at ``candidates[0]`` and keep work queued.

        Up to ``max_chunks`` consecutive chunks from the front of
        ``candidates`` are planned; each one without a running summary is
        submitted while ``can_submit()`` allows it. ``prepare(chunk)`` runs on
        the calling thread and returns ``(input_ids, request)`` (or ``None`` to
        leave the chunk to the inline path); the worker only runs
        ``summarize(request)``. ``keep_planning`` sees the
        chunks planned so far and may stop further look-ahead (for example
        once they already cover the sweep's token target).
        """
        max_chunks = max(1, int(max_chunks))
        planned_chunks: List[PlannedChunk] = []
        position = 0
        while position < len(candidates) and len(planned_chunks) < max_chunks:
            if planned_chunks and not keep_planning([p.chunk for p in planned_chunks]):
                break
            key = id(candidates[position])
            existing = self._plan.get(key)
            if existing is not None and not self._matches(existing, candidates, position):
                self._drop(key)
                existing = None
            if existing is None:
                rest = candidates[position:]
                for index in range(1, len(rest)):
                    if id(rest[index]) in self._plan:
                        rest = rest[:index]
                        break
                chunk = select(rest)
                if not chunk:
                    break
                existing = PlannedChunk(chunk=list(chunk))
                self._plan[key] = existing
            if existing.future is None and can_submit():
                prepared = prepare(existing.chunk)
                if prepared is not None:
                    existing.input_ids, request = prepared
                    existing.future = self._submit(request)
            planned_chunks.append(existing)
            position += len(existing.ids)
        if not planned_chunks:
            return []
        return planned_chunks[0].chunk

    def _submit(self, request: Any) -> Future:
        context = contextvars.copy_context()
        scope = _capture_host_aux_scope()
        summarize = self._summarize

        def run() -> Any:
            with scope():
                return summarize(request)

        self.submitted += 1
        return self._executor.submit(context.run, run)

    def take(self, chunk: List[Message], summary_inputs: List[Message]) -> Optional[Future]:
        """Remove ``chunk`` from the plan and return its running summary, if any.

        A future is returned only when it summarized exactly ``summary_inputs``;
        otherwise the plan entry is dropped and the caller summarizes inline.
        """
        if not chunk:
            return None
        key = id(chunk[0])
        planned = self._plan.get(key)
        if planned is None:
            return None
        if planned.ids != tuple(id(m) for m in chunk) or planned.future is None or (
            planned.input_ids != tuple(id(m) for m in summary_inputs)
        ):
            self._drop(key)
            return None
        self._plan.pop(key, None)
        return planned.future

    def has_started_work(self) -> bool:
        """Whether any planned chunk has a submitted, not-cancelled summary."""
        return any(
            planned.future is not None and not planned.future.cancelled()
            for planned in self._plan.values()
        )

    def pending(self) -> int:
        """Submitted summaries not yet taken by the sweep (running or done)."""
        return sum(
            1 for planned in self._plan.values()
            if planned.future is not None and not planned.future.cancelled()
        )

    def in_flight(self) -> int:
        return sum(
            1 for planned in self._plan.values()
            if planned.future is not None and not planned.future.done()
        )

    def close(self) -> None:
        """Stop queued work; running calls finish under their own deadline."""
        for key in list(self._plan):
            self._drop(key)
        self._executor.shutdown(wait=False, cancel_futures=True)
