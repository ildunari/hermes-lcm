"""Concurrent leaf-summary prefetch for the threshold full sweep.

A threshold full sweep summarizes a run of independent raw chunks, oldest
first. Each summary call is slow (tens of seconds on a hosted model) while the
chunks themselves do not depend on each other, so the sweep can summarize the
next few chunks concurrently and still persist nodes strictly in order.

The prefetcher only runs provider calls. Planning, request preparation
(serialization reads engine state and may write externalized payload files)
and every DAG/store write stay on the sweep's own thread, which consumes
results one at a time, in chunk order, exactly as after an inline call.

Chunk boundaries are fixed when a chunk is planned. When the sweep asks for the
chunk that starts at its oldest eligible message, the prefetcher hands back the
planned chunk if it still lines up (same message objects), so the sweep does
not re-select a different boundary and waste the call. Plans that no longer
line up (an adaptive rescue consumed only a prefix, a replayed scaffold message
was dropped, the look-ahead shrank) are dropped; new chunks never overlap a
chunk that is still planned.

Workers are daemon threads. They inherit the sweep thread's context variables
and the host's auxiliary scope (progress hook, stream deadline, explicit-cancel
check), and :meth:`LeafSummaryPrefetcher.close` adds its own explicit cancel:
a call still streaming when the sweep stops is cancelled at its next chunk
through the host's explicit-cancel path (never a provider failure), and a
queued call never starts.
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib
import logging
import queue
import threading
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

Message = Dict[str, Any]
_STOP = object()


@dataclass
class PlannedChunk:
    chunk: List[Message]
    future: Optional[Future] = None
    ids: tuple[int, ...] = field(default=())
    # Identity of the messages the submitted summary was asked to summarize.
    input_ids: tuple[int, ...] = field(default=())

    def __post_init__(self) -> None:
        if not self.ids:
            self.ids = tuple(id(message) for message in self.chunk)


def _capture_host_aux_scope(
    stop_requested: Callable[[], bool],
) -> Callable[[], contextlib.AbstractContextManager]:
    """Capture this thread's Hermes auxiliary scope for replay on a worker.

    The replayed scope always installs interrupt protection with a cancel check
    that fires on the host's own cancel source or on ``stop_requested()``. The
    host's prompt-reading hook is deliberately not replayed: concurrent workers
    would each extend the host's compression deadline by their own wall time.
    Each hook is entered independently and best effort, so an older host
    without one of them still gets the others.
    """
    try:
        aux = importlib.import_module("agent.auxiliary_client")
    except Exception:
        return contextlib.nullcontext

    progress = getattr(getattr(aux, "_aux_progress", None), "hook", None)
    deadline = getattr(getattr(aux, "_aux_stream_deadline", None), "value", None)
    protection = getattr(aux, "_aux_interrupt_protection", None)
    host_event = getattr(protection, "cancel_event", None)
    host_check = getattr(protection, "cancel_check", None)
    host_is_set = getattr(host_event, "is_set", None)

    def cancel_requested() -> bool:
        if stop_requested():
            return True
        for source in (host_is_set, host_check):
            if callable(source):
                try:
                    if source():
                        return True
                except Exception:
                    logger.debug("host aux cancel check failed", exc_info=True)
        return False

    def enter(stack: contextlib.ExitStack, factory: Callable[[], Any]) -> None:
        try:
            stack.enter_context(factory())
        except Exception:
            logger.debug("LCM sweep worker could not install a host aux hook", exc_info=True)

    @contextlib.contextmanager
    def scope() -> Iterator[None]:
        with contextlib.ExitStack() as stack:
            if callable(getattr(aux, "aux_progress_hook", None)):
                enter(stack, lambda: aux.aux_progress_hook(progress))
            if callable(getattr(aux, "aux_stream_deadline", None)):
                enter(stack, lambda: aux.aux_stream_deadline(deadline))
            protect = getattr(aux, "aux_interrupt_protection", None)
            if callable(protect):
                def protection_scope() -> Any:
                    try:
                        # cancel_event stays unset: an inherited host Event
                        # would shadow the composed cancel_check.
                        return protect(True, cancel_check=cancel_requested)
                    except TypeError:  # host predates cancel_check
                        return protect(True)
                enter(stack, protection_scope)
            yield

    return scope


@contextlib.contextmanager
def sweep_stream_deadline(deadline: Optional[float]) -> Iterator[None]:
    """Cap the host's live stream deadline at the sweep's own ``deadline``.

    With a progress hook installed, Hermes treats a call's ``timeout`` as an
    inter-chunk idle timeout, so a steadily streaming summary would otherwise
    run on to the host's (much later) compression deadline after the sweep
    stopped waiting for it.
    """
    install = None
    host = None
    if deadline is not None:
        try:
            aux = importlib.import_module("agent.auxiliary_client")
            install = getattr(aux, "aux_stream_deadline", None)
            host = getattr(getattr(aux, "_aux_stream_deadline", None), "value", None)
        except Exception:
            install = None
    if not callable(install):
        yield
        return

    def clamped() -> float:
        try:
            current = host() if callable(host) else host
        except Exception:
            current = None
        if isinstance(current, (int, float)):
            return min(float(current), float(deadline))
        return float(deadline)

    with install(clamped):
        yield


class _DaemonWorkerPool:
    """FIFO pool of daemon threads (stdlib executor threads block interpreter exit)."""

    def __init__(self, workers: int, name: str) -> None:
        self._queue: "queue.SimpleQueue[Any]" = queue.SimpleQueue()
        self._threads = [
            threading.Thread(target=self._run, name=f"{name}_{index}", daemon=True)
            for index in range(max(1, int(workers)))
        ]
        self._started = False

    def submit(self, fn: Callable[[], Any]) -> Future:
        if not self._started:
            self._started = True
            for thread in self._threads:
                thread.start()
        future: Future = Future()
        self._queue.put((future, fn))
        return future

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                return
            future, fn = item
            if not future.set_running_or_notify_cancel():
                continue
            try:
                result = fn()
            except BaseException as exc:  # noqa: BLE001 - delivered to the consumer
                future.set_exception(exc)
            else:
                future.set_result(result)

    def shutdown(self) -> None:
        if self._started:
            for _ in self._threads:
                self._queue.put(_STOP)


class LeafSummaryPrefetcher:
    """Plan upcoming leaf chunks and summarize them on a small daemon pool."""

    def __init__(
        self,
        *,
        workers: int,
        summarize: Callable[[Dict[str, Any]], Any],
    ) -> None:
        self._workers = max(1, int(workers))
        self._summarize = summarize
        self._pool = _DaemonWorkerPool(self._workers, "lcm-sweep-leaf")
        self._plan: dict[int, PlannedChunk] = {}
        self._stop = threading.Event()
        self.submitted = 0
        self.discarded = 0
        # Submitted calls that started (or may have) and were dropped: spent
        # without becoming a persisted pass. They count against the budget.
        self.wasted = 0

    # -- planning -----------------------------------------------------------

    @staticmethod
    def _matches(planned: PlannedChunk, candidates: List[Message], start: int) -> bool:
        end = start + len(planned.ids)
        if end > len(candidates):
            return False
        return all(id(candidates[start + i]) == ident for i, ident in enumerate(planned.ids))

    def _drop(self, key: int) -> None:
        planned = self._plan.pop(key, None)
        if planned is None or planned.future is None:
            return
        self.discarded += 1
        if not planned.future.cancel():
            # Already running (or finished): its call was spent for nothing.
            self.wasted += 1

    def plan(
        self,
        candidates: List[Message],
        *,
        select: Callable[[List[Message], List[Message]], List[Message]],
        prepare: Callable[[List[Message]], Optional[tuple[tuple[int, ...], Any]]],
        max_chunks: int,
        can_submit: Callable[[], bool],
        keep_planning: Callable[[List[List[Message]]], bool] = lambda planned: True,
    ) -> List[Message]:
        """Return the chunk starting at ``candidates[0]`` and keep work queued.

        Up to ``max_chunks`` consecutive chunks from the front of
        ``candidates`` are planned. ``select(rest, remaining)`` cuts one chunk
        from ``rest`` (``remaining`` is every candidate from the same position,
        for sizing). Each planned chunk without a summary is submitted while
        ``can_submit()`` allows it; ``prepare(chunk)`` runs on the calling
        thread and returns ``(input_ids, request)`` or ``None`` to leave the
        chunk to the inline path. ``keep_planning`` sees the chunks planned so
        far and may stop further look-ahead. Planned entries that no longer
        line up with ``candidates`` or fall outside the look-ahead are dropped.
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
                remaining = candidates[position:]
                rest = remaining
                for index in range(1, len(rest)):
                    if id(rest[index]) in self._plan:
                        rest = rest[:index]
                        break
                chunk = select(rest, remaining)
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
        keep = {id(p.chunk[0]) for p in planned_chunks if p.chunk}
        for key in [key for key in self._plan if key not in keep]:
            self._drop(key)
        if not planned_chunks:
            return []
        return planned_chunks[0].chunk

    def _submit(self, request: Any) -> Future:
        context = contextvars.copy_context()
        scope = _capture_host_aux_scope(self._stop.is_set)
        summarize = self._summarize
        stop = self._stop

        def run() -> Any:
            if stop.is_set():
                raise RuntimeError("LCM sweep stopped before this summary started")
            with scope():
                return summarize(request)

        self.submitted += 1
        return self._pool.submit(lambda: context.run(run))

    def take(self, chunk: List[Message], summary_inputs: List[Message]) -> Optional[Future]:
        """Remove ``chunk`` from the plan and return its submitted summary, if any.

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

    def pending(self) -> int:
        """Submitted summaries not yet taken by the sweep (queued, running or done)."""
        return sum(
            1 for planned in self._plan.values()
            if planned.future is not None and not planned.future.cancelled()
        )

    def close(self) -> None:
        """Cancel queued calls and stop running ones at their next streamed chunk."""
        self._stop.set()
        for key in list(self._plan):
            self._drop(key)
        self._pool.shutdown()
