"""Bounded per-rank fetch queues feeding synchronized training steps."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import simpy

from .core import Device, Link, _seconds
from .storage import StoragePointer, TieredStore
from .timing import HardwareTiming

Batch = Sequence[Sequence[StoragePointer]]


@dataclass(frozen=True)
class Step:
    number: int
    samples: int
    exposed_s: float
    rank_wait_s: tuple[float, ...]


@dataclass
class Ledger:
    issued: int = 0
    handed: int = 0
    discarded: int = 0
    peak: int = 0


class PrefetchCursor:
    """Bound both scans and submissions, independently of instantaneous completions."""

    def __init__(self, *, max_scan: int, max_submit: int):
        if not all(isinstance(x, int) and x > 0 for x in (max_scan, max_submit)):
            raise ValueError("expected positive scan and submission limits")
        self.max_scan = max_scan
        self.max_submit = max_submit
        self.position = 0

    def rewind(self, position: int):
        """Revisit an eviction or an asynchronously rejected request."""
        self.position = min(self.position, position)

    def advance(
        self,
        start: int,
        stop: int,
        *,
        eligible: Callable[[int], bool],
        submit: Callable[[int], bool],
    ) -> int:
        """Skip hits and stop at the first rejected request. Return accepted count."""
        self.position = max(start, self.position)
        end = min(stop, self.position + self.max_scan)
        accepted = 0
        while self.position < end and accepted < self.max_submit:
            if eligible(self.position):
                if not submit(self.position):
                    break
                accepted += 1
            self.position += 1
        return accepted


class Pipeline:
    """One ordered fetch lane per rank, with at most one batch of lookahead."""

    def __init__(
        self,
        store: TieredStore,
        devices: Sequence[Device],
        links: Sequence[Link],
        timing: HardwareTiming,
        *,
        depth: int = 3,
        workers: int = 2,
        handoff_s: float = 0,
    ):
        self.sim = store.sim
        self.env = store.env
        if not devices or len(set(devices)) != len(devices) or len(links) != len(devices):
            raise ValueError("expected distinct devices and one link per rank")
        if any(x.sim is not self.sim for x in (*devices, *links)):
            raise ValueError("all resources must share a simulation")
        if not all(isinstance(x, int) and x >= 1 for x in (depth, workers)):
            raise ValueError("depth and workers must be positive")
        self.store = store
        self.devices = tuple(devices)
        self.links = tuple(links)
        self._timing = timing
        self.depth = depth
        self.handoff_s = _seconds(handoff_s)
        self._slots = [simpy.Resource(self.env, capacity=workers) for _ in devices]
        self._pending = [deque() for _ in devices]
        self._preview = None
        self._active = False
        self._trained = 0
        self.ledger = Ledger()
        self.steps: list[Step] = []

    def _load(self, rank, ref):
        with self._slots[rank].request() as slot:
            yield slot
            try:
                current = yield self.store.acquire(ref.key)
                try:
                    if current.generation != ref.generation or current.size_bytes != ref.size_bytes:
                        raise RuntimeError(f"stale reference: {ref.key}")
                    obj = yield self.store.get(ref.key, restore=False)
                    yield self.links[rank].transfer(obj.size_bytes, "fetch", rank=rank, key=ref.key)
                finally:
                    yield self.store.release(ref.key)
            except (KeyError, RuntimeError, ValueError, OSError) as error:
                # An early preview can finish before a consumer is waiting on it.
                return error

    def _receive(self, rank, current, future):
        pending = self._pending[rank]
        # The prefix already in flight was submitted by the previous step.
        remaining = iter(current[len(pending) :] + future)

        def fill():
            while len(pending) < self.depth:
                ref = next(remaining, None)
                if ref is None:
                    break
                pending.append(self.env.process(self._load(rank, ref)))
                self.ledger.issued += 1
            self.ledger.peak = max(self.ledger.peak, sum(map(len, self._pending)))

        fill()
        wait = 0.0
        for ref in current:
            start = self.sim.now
            error = yield pending[0]
            pending.popleft()
            if error is not None:
                self.ledger.discarded += 1
                return error
            wait += self.sim.now - start
            self.ledger.handed += 1
            self.sim.emit("handoff", key=ref.key, rank=rank, generation=ref.generation)
            fill()
            if self.handoff_s:
                yield self.env.timeout(self.handoff_s)
        return wait

    def step(self, ranks: Batch, *, preview: Batch | None = None) -> simpy.Process:
        """Consume a fixed assignment. Preview only published references for the next step."""
        current = tuple(map(tuple, ranks))
        future = tuple(map(tuple, preview)) if preview is not None else None
        if not 1 <= len(current) <= len(self.devices) or not all(current):
            raise ValueError("each active rank needs work")
        if future is not None and (len(future) != len(current) or not all(future)):
            raise ValueError("preview must use the current rank count")
        for batch in (current, future or ()):
            keys = [ref.key for part in batch for ref in part]
            if len(keys) != len(set(keys)):
                raise ValueError("duplicate key within a step")
        return self.env.process(self._step(current, future))

    @staticmethod
    def _assignment(batch):
        return tuple(
            tuple((ref.key, ref.generation, ref.size_bytes) for ref in lane) for lane in batch
        )

    def _step(self, current, future):
        if self._active:
            raise RuntimeError("pipeline is busy")
        if self._preview is not None and self._preview != self._assignment(current):
            raise ValueError("assignment changed; drain the previous preview first")
        self._active = True
        try:
            start = self.sim.now
            number = len(self.steps) + 1
            count = sum(map(len, current))
            self.sim.emit("train_step_start", step=number)
            receivers = [
                self.env.process(self._receive(i, part, future[i] if future else ()))
                for i, part in enumerate(current)
            ]
            yield self.env.all_of(receivers)
            for receiver in receivers:
                if isinstance(receiver.value, Exception):
                    yield from self._discard()
                    raise receiver.value
            self._preview = self._assignment(future) if future is not None else None
            step = Step(number, count, self.sim.now - start, tuple(r.value for r in receivers))
            yield self._timing.train(self.devices[: len(current)], count)
            self.steps.append(step)
            self._trained += count
            self.sim.emit(
                "train_step_complete", step=number, samples=count, exposed_s=step.exposed_s
            )
            return step
        finally:
            self._active = False

    def _discard(self):
        events = [event for lane in self._pending for event in lane]
        yield self.env.all_of(events)
        self.ledger.discarded += len(events)
        for lane in self._pending:
            lane.clear()
        self._preview = None

    def drain(self) -> simpy.Process:
        """Wait for issued preview transfers and discard them before switching ranks."""
        return self.env.process(self._drain())

    def _drain(self):
        if self._active:
            raise RuntimeError("pipeline is busy")
        self._active = True
        try:
            yield from self._discard()
        finally:
            self._active = False

    def finish(self, expected: int) -> Ledger:
        ledger = self.ledger
        if self._active or self._preview is not None or any(self._pending):
            raise RuntimeError("pipeline has unfinished work")
        if not (
            ledger.handed == self._trained == expected
            and ledger.handed + ledger.discarded == ledger.issued
        ):
            raise RuntimeError("fetch or training ledger mismatch")
        return ledger
