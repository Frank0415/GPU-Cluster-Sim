"""Run cooperative Python functions on the simulation clock."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

import simpy

from .core import Simulation, _seconds

T = TypeVar("T")


class BlockingRuntime:
    """Suspend a synchronous controller at explicit wait and sleep calls."""

    def __init__(self, simulation: Simulation):
        try:
            from greenlet import greenlet
        except ImportError as exc:
            raise ImportError("Install gpu-cluster-sim[sync] to use BlockingRuntime") from exc
        self.simulation = simulation
        self._greenlet = greenlet
        self._children = set()

    def spawn(self, function: Callable[..., T], *args: Any, **kwargs: Any) -> simpy.Process:
        """Return a process that forwards the function's result or exception."""

        def driver():
            child = self._greenlet(lambda: function(*args, **kwargs))
            self._children.add(child)
            try:
                result = child.switch()
                while not child.dead:
                    try:
                        value = yield result
                    except Exception as exc:
                        if not result.triggered or result.ok:
                            raise
                        result = child.throw(exc)
                    else:
                        result = child.switch(value)
                return result
            finally:
                self._children.discard(child)

        return self.simulation.env.process(driver())

    def _current(self):
        child = self._greenlet.getcurrent()
        if child not in self._children:
            raise RuntimeError("wait and sleep require a spawned function")
        return child

    def wait(self, event: simpy.Event) -> Any:
        if not isinstance(event, simpy.Event) or event.env is not self.simulation.env:
            raise ValueError("event belongs to a different simulation")
        return self._current().parent.switch(event)

    def sleep(self, duration_s: float) -> None:
        self._current().parent.switch(self.simulation.env.timeout(_seconds(duration_s)))

    def monotonic(self) -> float:
        return self.simulation.now

    def run(self, function: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Run one controller to completion from outside the event loop."""
        return self.simulation.run(until=self.spawn(function, *args, **kwargs))
