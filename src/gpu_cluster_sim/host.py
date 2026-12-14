"""Opt-in host measurements for synchronous Python code and native threads."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")


class _ThreadState(threading.local):
    def __init__(self):
        self.depth = 0
        self.pending = []


_state = _ThreadState()


def _stamp():
    return time.perf_counter_ns(), time.thread_time_ns()


def _stack(frame=None):
    """Return caller locations without source text, arguments or frame references."""
    if frame is None:
        frame = sys._getframe(1)
    locations = []
    while frame is not None and len(locations) < 12:
        code = frame.f_code
        if code.co_filename == __file__:
            if code.co_name == "invoke":
                break
        else:
            locations.append(
                f"{os.path.basename(code.co_filename)}:{frame.f_lineno} in {code.co_name}"
            )
        frame = frame.f_back
    return locations


class HostObserver:
    """Collect completed host spans separately from SimPy events."""

    def __init__(self, *, stack_threshold_ns: int | None = None, max_records: int | None = 65_536):
        if stack_threshold_ns is not None and stack_threshold_ns < 0:
            raise ValueError("stack_threshold_ns must be nonnegative")
        self.stack_threshold_ns = stack_threshold_ns
        if max_records is not None and max_records < 1:
            raise ValueError("max_records must be positive or None")
        self._rows: deque[dict] = deque(maxlen=max_records)
        self._active: dict[int, dict] = {}
        self._guard = threading.Lock()
        self.dropped = 0

    def wrap_lock(self, name: str, lock) -> ObservedLock:
        """Wrap an existing Lock or RLock before starting its users."""
        return ObservedLock(self, name, lock)

    def submit(
        self, pool: ThreadPoolExecutor, name: str, fn: Callable[..., T], /, *args, **kwargs
    ) -> Future[T]:
        """Schedule a measured call on a caller-owned thread pool. Do not wait in SimPy."""

        def invoke():
            tid = threading.get_ident()
            task = {"name": name, "thread_id": tid, "thread_name": threading.current_thread().name}
            with self.measure(name):
                with self._guard:
                    self._active[tid] = task
                try:
                    return fn(*args, **kwargs)
                finally:
                    with self._guard:
                        del self._active[tid]

        return pool.submit(invoke)

    def live_snapshot(self) -> list[dict]:
        """Sample locations of running submissions without waiting for completion."""
        if _state.depth:
            raise RuntimeError("sample from a supervisor outside observed locks")
        with self._guard:
            active = self._active.copy()
        if not active:
            return []
        frames = {tid: frame for tid, frame in sys._current_frames().items() if tid in active}
        now = time.perf_counter_ns()
        rows = []
        for tid, task in active.items():
            frame = frames.get(tid)
            if frame is None:
                continue
            stack = _stack(frame)
            with self._guard:
                if self._active.get(tid) is not task:
                    continue
            rows.append(
                dict(
                    task,
                    kind="host.live",
                    clock="host",
                    pid=os.getpid(),
                    sampled_ns=now,
                    stack=stack,
                )
            )
        return rows

    @contextmanager
    def measure(self, name: str, *, units: int = 1) -> Iterator[None]:
        """Measure a method call. Only successful calls contribute completed units."""
        if units < 0:
            raise ValueError("units must be nonnegative")
        start, cpu = _stamp()
        ok = False
        try:
            yield
            ok = True
        finally:
            end, cpu_end = _stamp()
            self._record(
                kind="host.method",
                name=name,
                start_ns=start,
                end_ns=end,
                wall_ns=end - start,
                cpu_ns=cpu_end - cpu,
                ok=ok,
                units=units if ok else 0,
            )

    def _record(self, **row):
        if _state.depth:
            _state.pending.append((self, row))
            return
        if _state.pending:
            pending, _state.pending = _state.pending, []
            for observer, deferred in pending:
                observer._publish(deferred)
        self._publish(row)

    def _publish(self, row):
        try:
            row["clock"] = "host"
            row["pid"] = os.getpid()
            row["thread_id"] = threading.get_ident()
            row["thread_name"] = threading.current_thread().name
            threshold = self.stack_threshold_ns
            longest = max(row["wait_ns"], row["hold_ns"]) if "wait_ns" in row else row["wall_ns"]
            if threshold is not None and longest >= threshold:
                with suppress(Exception):
                    row["stack"] = _stack()
                if "stack" not in row:
                    row["stack_unavailable"] = True
            with self._guard:
                if len(self._rows) == self._rows.maxlen:
                    self.dropped += 1
                self._rows.append(row)
        except Exception:  # noqa: BLE001
            # Instrumentation must never replace an application exception.
            with self._guard:
                self.dropped += 1

    def snapshot(self) -> list[dict]:
        """Copy completed measurements in publication order."""
        with self._guard:
            rows = list(self._rows)
        return [dict(r, stack=r["stack"].copy()) if "stack" in r else r.copy() for r in rows]

    def drain(self) -> list[dict]:
        """Take all published rows. Workers can continue while the caller persists this batch."""
        with self._guard:
            batch = self._rows
            self._rows = deque(maxlen=batch.maxlen)
        return list(batch)

    def method_stats(self, name: str) -> dict:
        """Summarize completed calls over the first start to last finish interval."""
        with self._guard:
            published = list(self._rows)
        rows = [r for r in published if r["kind"] == "host.method" and r["name"] == name]
        if not rows:
            raise KeyError(name)
        elapsed = max(r["end_ns"] for r in rows) - min(r["start_ns"] for r in rows)
        wall = sum(r["wall_ns"] for r in rows)
        cpu = sum(r["cpu_ns"] for r in rows)
        units = sum(r["units"] for r in rows)
        return {
            "calls": len(rows),
            "failed": sum(not r["ok"] for r in rows),
            "units": units,
            "elapsed_ns": elapsed,
            "wall_ns": wall,
            "cpu_ns": cpu,
            "cpu_fraction": cpu / wall if wall else None,
            "units_per_s": units * 1e9 / elapsed if elapsed else None,
        }

    def write_jsonl(self, path: str | Path, *, virtual_events: Iterable[dict] = ()) -> None:
        """Export two explicitly labeled clock domains without aligning their origins."""
        if _state.depth:
            raise RuntimeError("export after releasing observed locks")
        with Path(path).open("x", encoding="utf-8") as stream:
            for event in virtual_events:
                if "time_s" not in event or event.get("clock", "virtual") != "virtual":
                    raise ValueError("expected virtual events with time_s")
                stream.write(json.dumps(dict(event, clock="virtual")) + "\n")
            stream.writelines(json.dumps(row) + "\n" for row in self.snapshot())


class ObservedLock:
    """Measure outermost holds. Acquire and release on the same thread."""

    def __init__(self, observer, name, lock):
        self._observer = observer
        self._name = name
        self._lock = lock
        self._local = threading.local()

    def acquire(self, blocking=True, timeout=-1) -> bool:
        depth = getattr(self._local, "depth", 0)
        if depth:
            acquired = self._lock.acquire(blocking, timeout)
            if acquired:
                self._local.depth += 1
            return acquired
        start = _stamp()
        contended = None
        if blocking is True and timeout == -1:
            acquired = self._lock.acquire(False)
            contended = not acquired
            if not acquired:
                acquired = self._lock.acquire()
        else:
            acquired = self._lock.acquire(blocking, timeout)
        entered = _stamp()
        if acquired:
            self._local.span = start, entered, contended
            self._local.depth = 1
            _state.depth += 1
        else:
            self._finish(start, entered, entered, True, False, False)
        return acquired

    def _finish(self, start, entered, end, contended, acquired, ok):
        self._observer._record(
            kind="host.lock",
            name=self._name,
            acquired=acquired,
            contended=contended,
            ok=ok,
            start_ns=start[0],
            end_ns=end[0],
            wait_ns=entered[0] - start[0],
            wait_cpu_ns=entered[1] - start[1],
            hold_ns=end[0] - entered[0],
            hold_cpu_ns=end[1] - entered[1],
        )

    def release(self) -> None:
        self._release(True)

    def _release(self, ok):
        depth = getattr(self._local, "depth", 0)
        if not depth:
            raise RuntimeError("release requires an acquisition on this thread")
        if depth > 1:
            self._lock.release()
            self._local.depth -= 1
            return
        start, entered, contended = self._local.span
        end = _stamp()
        self._lock.release()
        self._local.depth = 0
        _state.depth -= 1
        self._finish(start, entered, end, contended, True, ok)

    def __enter__(self):
        return self.acquire()

    def __exit__(self, exc_type, exc, tb):
        self._release(exc_type is None)
