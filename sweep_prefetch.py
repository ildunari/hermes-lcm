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
source). Every call runs under :func:`sweep_call_scope`, whose explicit-cancel
check also fires at the sweep deadline, when the chunk is dropped and when the
prefetcher closes, so a call the sweep no longer wants is stopped through
Hermes' explicit-cancel path (never a provider failure, no fallback route, no
unhealthy mark) and a queued call never starts.
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib
import logging
import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional

from .escalation import SummaryDeadlineExhausted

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
    # Set when this chunk is dropped: its running call stops at the next chunk.
    cancel: threading.Event = field(default_factory=threading.Event)
    # Set (under ``lock``) once a worker is about to start the provider call;
    # a chunk dropped before that point cost nothing.
    started: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        if not self.ids:
            self.ids = tuple(id(message) for message in self.chunk)


def _aux_module() -> Any:
    try:
        return importlib.import_module("agent.auxiliary_client")
    except Exception:
        return None


def _host_cancel_source(aux: Any) -> Callable[[], bool]:
    """This thread's explicit-cancel source (host Event or check), read live."""
    protection = getattr(aux, "_aux_interrupt_protection", None)
    host_is_set = getattr(getattr(protection, "cancel_event", None), "is_set", None)
    host_check = getattr(protection, "cancel_check", None)

    def cancelled() -> bool:
        for source in (host_is_set, host_check):
            if callable(source):
                try:
                    if source():
                        return True
                except Exception:
                    logger.debug("host aux cancel check failed", exc_info=True)
        return False

    return cancelled


def _enter(stack: contextlib.ExitStack, factory: Callable[[], Any]) -> bool:
    try:
        stack.enter_context(factory())
        return True
    except Exception:
        logger.debug("LCM sweep could not install a host aux hook", exc_info=True)
        return False


@contextlib.contextmanager
def sweep_stream_deadline(deadline: Optional[float]) -> Iterator[None]:
    """Cap the host's live stream deadline at the sweep's own ``deadline``.

    Fallback for hosts whose interrupt protection predates ``cancel_check``:
    with a progress hook installed, Hermes treats a call's ``timeout`` as an
    inter-chunk idle timeout, so a steadily streaming summary would otherwise
    run on to the host's (much later) compression deadline.
    """
    install = None
    host = None
    if deadline is not None:
        aux = _aux_module()
        install = getattr(aux, "aux_stream_deadline", None)
        host = getattr(getattr(aux, "_aux_stream_deadline", None), "value", None)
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


@contextlib.contextmanager
def sweep_call_scope(
    deadline: Optional[float],
    stop_check: Optional[Callable[[], bool]] = None,
) -> Iterator[None]:
    """Run auxiliary calls so the sweep can stop them without a provider failure.

    Installs Hermes interrupt protection whose explicit-cancel check fires on
    the host's own cancel source, on ``stop_check()`` or once ``deadline``
    passes. Hermes unwinds an explicitly cancelled call at once and as a
    ``BaseException``: no fallback route is tried, no route is marked
    unhealthy, no LCM circuit-breaker failure is recorded. A cancel caused by
    the sweep (deadline or stop) leaves this scope as
    :class:`~hermes_lcm.escalation.SummaryDeadlineExhausted`; a host cancel is
    re-raised unchanged. On hosts without ``cancel_check`` support the live
    stream deadline is capped at ``deadline`` instead.
    """
    aux = _aux_module() if deadline is not None or stop_check is not None else None
    if aux is None:
        yield
        return
    host_cancelled = _host_cancel_source(aux)

    def sweep_stopped() -> bool:
        if stop_check is not None:
            try:
                if stop_check():
                    return True
            except Exception:
                logger.debug("LCM sweep stop check failed", exc_info=True)
        return deadline is not None and time.monotonic() >= deadline

    def cancel_requested() -> bool:
        return host_cancelled() or sweep_stopped()

    cancellation = getattr(aux, "AuxiliaryExplicitCancellation", None)
    with contextlib.ExitStack() as stack:
        protection = getattr(aux, "_aux_interrupt_protection", None)
        protect = getattr(aux, "aux_interrupt_protection", None)
        check_installed = False
        if callable(protect):
            try:
                stack.enter_context(protect(True, cancel_check=cancel_requested))
                check_installed = True
            except TypeError:  # host predates cancel_check
                _enter(stack, lambda: protect(True))
            except Exception:
                logger.debug("LCM sweep could not install interrupt protection", exc_info=True)
        outer_event = getattr(protection, "cancel_event", None)
        if check_installed and protection is not None and outer_event is not None:
            # Hermes prefers an inherited cancel_event over cancel_check, so an
            # outer Event would hide the composed check. Its is_set is already
            # part of host_cancelled(); park it while the check is installed.
            protection.cancel_event = None
            stack.callback(setattr, protection, "cancel_event", outer_event)
        if deadline is not None:
            # Belt and braces: Hermes checks the explicit cancel before the
            # stream deadline, so with cancel_check support the cancel wins at
            # the deadline; on older hosts this clamp is the only stop.
            _enter(stack, lambda: sweep_stream_deadline(deadline))
        try:
            yield
        except BaseException as exc:
            if (
                isinstance(cancellation, type)
                and isinstance(exc, cancellation)
                and not host_cancelled()
                and sweep_stopped()
            ):
                raise SummaryDeadlineExhausted(
                    "summary call stopped at the sweep deadline"
                ) from exc
            raise


def _capture_host_aux_scope() -> Callable[[], contextlib.AbstractContextManager]:
    """Capture this thread's Hermes auxiliary scope for replay on a worker.

    Replays the host's progress hook, stream deadline and explicit-cancel
    source (as a composed check, never as the host Event). The host's
    prompt-reading hook is deliberately not replayed: concurrent workers would
    each extend the host's compression deadline by their own wall time. Each
    hook is entered independently, so an older host still gets the others.
    """
    aux = _aux_module()
    if aux is None:
        return contextlib.nullcontext

    progress = getattr(getattr(aux, "_aux_progress", None), "hook", None)
    deadline = getattr(getattr(aux, "_aux_stream_deadline", None), "value", None)
    host_cancelled = _host_cancel_source(aux)

    @contextlib.contextmanager
    def scope() -> Iterator[None]:
        with contextlib.ExitStack() as stack:
            if callable(getattr(aux, "aux_progress_hook", None)):
                _enter(stack, lambda: aux.aux_progress_hook(progress))
            if callable(getattr(aux, "aux_stream_deadline", None)):
                _enter(stack, lambda: aux.aux_stream_deadline(deadline))
            protect = getattr(aux, "aux_interrupt_protection", None)
            if callable(protect):
                def protection_scope() -> Any:
                    try:
                        return protect(True, cancel_check=host_cancelled)
                    except TypeError:  # host predates cancel_check
                        return protect(True)
                _enter(stack, protection_scope)
            yield

    return scope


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


class _CallSlots:
    """Concurrency limit shared by worker calls and the sweep's inline calls.

    A waiting inline call has priority: workers do not take a freed slot
    while the sweep thread waits for one, so a rescue of the oldest chunk is
    never starved by younger prefetched work.
    """

    def __init__(self, limit: int) -> None:
        self._limit = max(1, int(limit))
        self._running = 0
        self._inline_waiting = 0
        self._cond = threading.Condition()

    @property
    def running(self) -> int:
        with self._cond:
            return self._running

    def acquire_worker(self, stopped: Callable[[], bool]) -> bool:
        with self._cond:
            while self._running >= self._limit or self._inline_waiting:
                if stopped():
                    return False
                self._cond.wait(0.05)
            if stopped():
                return False
            self._running += 1
            return True

    def acquire_inline(self, check: Callable[[], None]) -> None:
        """Block until a slot is free; ``check()`` may raise to give up."""
        with self._cond:
            self._inline_waiting += 1
            try:
                while self._running >= self._limit:
                    self._cond.release()
                    try:
                        check()
                    finally:
                        self._cond.acquire()
                    if self._running >= self._limit:
                        self._cond.wait(0.05)
                self._running += 1
            finally:
                self._inline_waiting -= 1
                self._cond.notify_all()

    def release(self) -> None:
        with self._cond:
            self._running = max(0, self._running - 1)
            self._cond.notify_all()


class _NotStarted(RuntimeError):
    """A queued summary was stopped before its provider call started."""


class LeafSummaryPrefetcher:
    """Plan upcoming leaf chunks and summarize them on a small daemon pool."""

    def __init__(
        self,
        *,
        workers: int,
        summarize: Callable[[Dict[str, Any], Callable[[], bool]], Any],
    ) -> None:
        """``summarize(request, stop_check)`` runs on a worker thread.

        It must run its provider calls so that ``stop_check()`` turning true
        stops them (see :func:`sweep_call_scope`).
        """
        self._workers = max(1, int(workers))
        self._summarize = summarize
        self._pool = _DaemonWorkerPool(self._workers, "lcm-sweep-leaf")
        self._slots = _CallSlots(self._workers)
        self._plan: dict[int, PlannedChunk] = {}
        self._stop = threading.Event()
        self.submitted = 0
        self.discarded = 0
        # Submitted calls that started (or may have) without becoming a
        # persisted pass. They count against the sweep's pass budget.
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
        with planned.lock:
            planned.cancel.set()
            started = planned.started
        if not planned.future.cancel() and started:
            # Its provider call started (or finished): spent for nothing.
            self.wasted += 1

    def plan(
        self,
        candidates: List[Message],
        *,
        select: Callable[[List[Message], int], List[Message]],
        prepare: Callable[[List[Message]], Optional[tuple[tuple[int, ...], Any]]],
        max_chunks: int,
        can_submit: Callable[[], bool],
        keep_planning: Callable[[List[List[Message]]], bool] = lambda planned: True,
    ) -> List[Message]:
        """Return the chunk starting at ``candidates[0]`` and keep work queued.

        First drops every planned entry that is no longer a contiguous run of
        ``candidates``. Then plans up to ``max_chunks`` consecutive chunks from
        the front: ``select(rest, position)`` cuts one chunk from ``rest``
        (which ends before the next still-planned chunk), and ``keep_planning``
        sees the chunks planned so far and may stop the look-ahead. Entries
        outside the look-ahead are dropped before anything new is submitted,
        so their slots are free. Finally each planned chunk without a summary
        is submitted, oldest first, while ``can_submit()`` allows it;
        ``prepare(chunk)`` runs on the calling thread and returns
        ``(input_ids, request)`` or ``None`` to leave the chunk inline.
        """
        position_of = {id(message): index for index, message in enumerate(candidates)}
        for key, planned in list(self._plan.items()):
            start = position_of.get(key)
            if start is None or not self._matches(planned, candidates, start):
                self._drop(key)

        max_chunks = max(1, int(max_chunks))
        planned_chunks: List[PlannedChunk] = []
        position = 0
        while position < len(candidates) and len(planned_chunks) < max_chunks:
            if planned_chunks and not keep_planning([p.chunk for p in planned_chunks]):
                break
            key = id(candidates[position])
            existing = self._plan.get(key)
            if existing is None:
                rest = candidates[position:]
                for index in range(1, len(rest)):
                    if id(rest[index]) in self._plan:
                        rest = rest[:index]
                        break
                chunk = select(rest, position)
                if not chunk:
                    break
                existing = PlannedChunk(chunk=list(chunk))
                self._plan[key] = existing
            planned_chunks.append(existing)
            position += len(existing.ids)

        keep = {id(p.chunk[0]) for p in planned_chunks if p.chunk}
        for key in [key for key in self._plan if key not in keep]:
            self._drop(key)

        for planned in planned_chunks:
            if planned.future is not None:
                continue
            if not can_submit():
                break
            prepared = prepare(planned.chunk)
            if prepared is not None:
                planned.input_ids, request = prepared
                planned.future = self._submit(request, planned)
        if not planned_chunks:
            return []
        return planned_chunks[0].chunk

    def _submit(self, request: Any, planned: PlannedChunk) -> Future:
        context = contextvars.copy_context()
        scope = _capture_host_aux_scope()
        summarize = self._summarize
        stop = self._stop
        slots = self._slots
        chunk_cancel = planned.cancel

        def stop_check() -> bool:
            return stop.is_set() or chunk_cancel.is_set()

        def run() -> Any:
            if not slots.acquire_worker(stop_check):
                raise _NotStarted("LCM sweep stopped before this summary started")
            try:
                with planned.lock:
                    if stop_check():
                        raise _NotStarted("LCM sweep stopped before this summary started")
                    planned.started = True
                with scope():
                    return summarize(request, stop_check)
            finally:
                slots.release()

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

    def reclaim_queued(self, count: int) -> int:
        """Drop up to ``count`` tail-most planned chunks whose call has not started.

        Frees pass budget for the oldest chunk's rescue without wasting a
        provider call. Returns how many chunks were dropped.
        """
        reclaimed = 0
        for key in reversed(list(self._plan)):
            if reclaimed >= count:
                break
            planned = self._plan[key]
            if planned.future is None or planned.future.done():
                continue
            with planned.lock:
                if planned.started:
                    continue
                planned.cancel.set()
            planned.future.cancel()
            self._plan.pop(key, None)
            self.discarded += 1
            reclaimed += 1
        return reclaimed

    @contextlib.contextmanager
    def inline_call_slot(self, check: Callable[[], None]) -> Iterator[None]:
        """Hold one of the shared call slots for an inline call on the sweep thread."""
        self._slots.acquire_inline(check)
        try:
            yield
        finally:
            self._slots.release()

    def pending(self) -> int:
        """Submitted summaries not yet taken by the sweep (queued, running or done)."""
        return sum(
            1 for planned in self._plan.values()
            if planned.future is not None and not planned.future.cancelled()
        )

    def close(self) -> None:
        """Cancel queued calls and stop running ones through the explicit-cancel path."""
        self._stop.set()
        for key in list(self._plan):
            self._drop(key)
        self._pool.shutdown()
