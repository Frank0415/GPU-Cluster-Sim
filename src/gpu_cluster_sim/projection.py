"""Bounded, asynchronous compaction of versioned storage objects."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import simpy

from .core import Link
from .storage import StoragePointer, TieredStore


@dataclass
class ProjectionStats:
    submitted: int = 0
    completed: int = 0
    declined: int = 0
    failed: int = 0
    cancelled: int = 0
    saved_bytes: int = 0
    active_s: float = 0.0
    peak: int = 0


class ProjectionWorker:
    """One virtual worker. Offers never block and never pin queued objects."""

    def __init__(self, store: TieredStore, link: Link, *, depth: int = 8, headroom_bytes: int = 0):
        if (
            not isinstance(depth, int)
            or depth < 1
            or not isinstance(headroom_bytes, int)
            or headroom_bytes < 0
        ):
            raise ValueError("expected positive depth and nonnegative headroom")
        if link.sim is not store.sim:
            raise ValueError("link belongs to another simulation")
        self.store = store
        self.link = link
        self.depth = depth
        self.headroom = headroom_bytes
        self.stats = ProjectionStats()
        self._queue = deque()
        self._pending = set()
        self._worker = None

    def offer(self, ref: StoragePointer, size_bytes: int, *, reuse_read: bool = False) -> bool:
        """Return False for a full queue, duplicate generation or non-shrinking copy."""
        identity = (ref.key, ref.generation)
        if not isinstance(size_bytes, int) or not 0 < size_bytes < ref.size_bytes:
            return False
        if len(self._pending) >= self.depth or identity in self._pending:
            return False
        self._pending.add(identity)
        self._queue.append((ref, size_bytes, reuse_read))
        self.stats.submitted += 1
        self.stats.peak = max(self.stats.peak, len(self._pending))
        if self._worker is None or self._worker.triggered:
            self._worker = self.store.env.process(self._run())
        return True

    def scan(
        self,
        candidates: Iterable[tuple[StoragePointer, int]],
        *,
        demand_pending: Callable[[], bool],
    ) -> int:
        """Inspect at most one queue depth of candidates while demand is idle."""
        admitted = 0
        iterator = iter(candidates)
        for _ in range(self.depth):
            if len(self._pending) >= self.depth or demand_pending():
                break
            candidate = next(iterator, None)
            if candidate is None:
                break
            admitted += self.offer(*candidate)
        return admitted

    def _run(self):
        while self._queue:
            ref, size, reuse = self._queue.popleft()
            start = self.store.sim.now
            try:
                new = yield self.store.compact(
                    ref, size, self.link, reuse_read=reuse, headroom_bytes=self.headroom
                )
            except BaseException:
                self.stats.failed += 1
                self.stats.cancelled += len(self._queue)
                while self._queue:
                    queued, _, _ = self._queue.popleft()
                    self._pending.remove((queued.key, queued.generation))
                raise
            finally:
                self.stats.active_s += self.store.sim.now - start
                self._pending.remove((ref.key, ref.generation))
            if new is None:
                self.stats.declined += 1
            else:
                self.stats.completed += 1
                self.stats.saved_bytes += ref.size_bytes - new.size_bytes

    def drain(self) -> simpy.Event:
        """Wait for already scheduled work, including its last publication."""
        return self._worker if self._worker is not None else self.store.env.timeout(0)
