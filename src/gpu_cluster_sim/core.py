"""Virtual time, gang scheduling and shared communication resources."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import count
from typing import Any

import simpy

_active_report = ContextVar("active_report", default=None)


def _seconds(value: float) -> float:
    if not math.isfinite(value) or value < 0:
        raise ValueError("duration must be finite and nonnegative")
    return float(value)


@dataclass(slots=True)
class _Job:
    devices: tuple[Device, ...]
    duration: float
    queued: float
    fields: dict
    done: simpy.Event
    waiting: int = 0
    successors: list[_Job] | None = None


class Simulation:
    """Own one virtual clock. Supply a trace sink to stream JSON-friendly records."""

    def __init__(self, *, trace: Callable[[dict], None] | None = None):
        self.env = simpy.Environment()
        self._trace = trace
        self.report = _active_report.get()
        if self.report is not None:
            self.report.attach(self)
        self._tails: dict[Device, _Job] = {}
        self._ids = count()

    @property
    def now(self) -> float:
        return self.env.now

    def emit(self, kind: str, **fields: Any) -> None:
        if self._trace is None and self.report is None:
            return
        row = {**fields, "time_s": self.now, "kind": kind}
        if self.report is not None:
            self.report.record(row)
        if self._trace is not None:
            self._trace(row)

    def run(self, until: simpy.Event | float | None = None) -> Any:
        """Run to a specific completion, virtual deadline, or queue exhaustion."""
        if isinstance(until, simpy.Event) and until.env is not self.env:
            raise ValueError("completion belongs to a different simulation")
        return self.env.run(until=until)

    def compute(
        self, devices: Sequence[Device], duration_s: float, op: str, **fields: Any
    ) -> simpy.Event:
        """Acquire all requested GPUs atomically. Disjoint jobs can run concurrently."""
        devices = tuple(devices)
        if not devices or (len(devices) > 1 and len(set(devices)) != len(devices)):
            raise ValueError("expected one or more distinct devices")
        if any(d.sim is not self for d in devices):
            raise ValueError("all devices must belong to this simulation")
        duration = _seconds(duration_s)
        meta = dict(fields, op=op, devices=[d.name for d in devices], job_id=next(self._ids))
        done = self.env.event()
        job = _Job(devices, duration, self.now, meta, done)
        # One dependency per device. Successors are appended in submission order,
        # including when two gangs share multiple devices.
        for device in devices:
            previous = self._tails.get(device)
            self._tails[device] = job
            if previous is not None:
                if previous.successors is None:
                    previous.successors = []
                previous.successors.append(job)
                job.waiting += 1
        self.emit("compute.queued", **meta)
        if not job.waiting:
            self.env.process(self._execute(job))
        return done

    def _execute(self, job: _Job):
        self.emit("compute.start", **dict(job.fields, queue_s=self.now - job.queued))
        yield self.env.timeout(job.duration)
        for device in job.devices:
            device.busy_s += job.duration
            if self._tails[device] is job:
                del self._tails[device]
        self.emit("compute.end", **dict(job.fields, duration_s=job.duration))
        job.done.succeed()
        if job.successors:
            for successor in job.successors:
                successor.waiting -= 1
                if not successor.waiting:
                    self.env.process(self._execute(successor))


class Device:
    """An exclusive compute stream. Share the same instance across clients."""

    def __init__(self, sim: Simulation, name: str):
        self.sim = sim
        self.name = name
        if sim.report is not None:
            sim.report.device(name)
        self.busy_s = 0.0

    def run(self, duration_s: float, op: str, **fields: Any) -> simpy.Event:
        return self.sim.compute([self], duration_s, op, **fields)


class Link:
    """Fixed request latency followed by max-min fair sharing of one bandwidth pool."""

    def __init__(self, sim: Simulation, name: str, bandwidth_Bps: float, latency_s: float = 0):
        if not math.isfinite(bandwidth_Bps) or bandwidth_Bps <= 0:
            raise ValueError("bandwidth_Bps must be positive and finite")
        self.sim = sim
        self.name = name
        self.bandwidth_Bps = bandwidth_Bps
        self.latency_s = _seconds(latency_s)
        self.bytes_transferred = 0
        self._active: list[tuple[float, int, simpy.Event]] = []
        self._last = sim.now
        self._service = 0.0
        self._alarm = math.inf

    def transfer(self, nbytes: int, op: str, **fields: Any) -> simpy.Event:
        if not isinstance(nbytes, int) or nbytes < 0:
            raise ValueError("nbytes must be a nonnegative integer")
        meta = dict(fields, link=self.name, op=op, nbytes=nbytes, job_id=next(self.sim._ids))
        return self.sim.env.process(self._transfer(meta))

    def _transfer(self, meta):
        start = self.sim.now
        self.sim.emit("transfer.start", **meta)
        if self.latency_s:
            yield self.sim.env.timeout(self.latency_s)
        size = meta["nbytes"]
        if size:
            self._advance()
            done = self.sim.env.event()
            heapq.heappush(self._active, (self._service + size, meta["job_id"], done))
            self._schedule()
            yield done
        self.bytes_transferred += size
        self.sim.emit("transfer.end", **dict(meta, duration_s=self.sim.now - start))

    def _advance(self):
        # Every active flow receives the same additional service, in bytes.
        now = self.sim.now
        if self._active:
            self._service += (now - self._last) * self.bandwidth_Bps / len(self._active)
        else:
            self._service = 0.0
        self._last = now

    def _schedule(self):
        if not self._active:
            return
        remaining = max(0.0, self._active[0][0] - self._service)
        delay = remaining * len(self._active) / self.bandwidth_Bps
        when = self.sim.now + delay
        # A new flow can delay a completion. An early wake-up just rechecks it.
        if when < self._alarm:
            self._alarm = when
            self.sim.env.timeout(delay).callbacks.append(self._wake)

    def _wake(self, _event):
        if self.sim.now != self._alarm:
            return
        self._alarm = math.inf
        self._advance()
        # Resolve roundoff when the residual delay is smaller than a clock tick.
        while self._active:
            remaining = self._active[0][0] - self._service
            if (
                self.sim.now + max(0, remaining) * len(self._active) / self.bandwidth_Bps
                > self.sim.now
            ):
                break
            heapq.heappop(self._active)[2].succeed()
        self._schedule()
