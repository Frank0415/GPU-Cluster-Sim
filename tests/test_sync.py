from __future__ import annotations

import pytest

from gpu_cluster_sim import Simulation
from gpu_cluster_sim.sync import BlockingRuntime

pytest.importorskip("greenlet")


def test_sleep_and_wait_use_virtual_time():
    sim = Simulation()
    runtime = BlockingRuntime(sim)
    gate = sim.env.timeout(0.25, value="ready")

    def controller():
        runtime.sleep(0.5)
        value = runtime.wait(gate)
        return runtime.monotonic(), value

    assert runtime.run(controller) == (0.5, "ready")
    assert sim.now == 0.5


def test_exceptions_are_replayed_on_completion():
    sim = Simulation()
    runtime = BlockingRuntime(sim)

    def controller():
        runtime.sleep(0.1)
        raise ValueError("controller failed")

    event = runtime.spawn(controller)
    with pytest.raises(ValueError, match="controller failed"):
        sim.run(until=event)


def test_wait_failure_reaches_controller():
    sim = Simulation()
    runtime = BlockingRuntime(sim)
    failed = sim.env.event()
    failed.fail(KeyError("missing"))

    def controller():
        with pytest.raises(KeyError, match="missing"):
            runtime.wait(failed)
        runtime.sleep(1)
        return "recovered"

    assert runtime.run(controller) == "recovered"


def test_sleep_outside_spawn_is_rejected():
    sim = Simulation()
    runtime = BlockingRuntime(sim)
    with pytest.raises(RuntimeError):
        runtime.sleep(0)


def test_multiple_functions_interleave_independently():
    sim = Simulation()
    runtime = BlockingRuntime(sim)
    seen = []

    def controller(name, delay):
        runtime.sleep(delay)
        seen.append((name, runtime.monotonic()))
        runtime.sleep(0.1)
        seen.append((name, runtime.monotonic()))
        return name

    first = runtime.spawn(controller, "first", 0.2)
    second = runtime.spawn(controller, "second", 0.1)
    assert sim.run(until=first) == "first"
    assert second.value == "second"
    assert seen[0][0] == "second"
    assert seen[1][0] == "first"
    assert [round(timestamp, 6) for _, timestamp in seen] == [0.1, 0.2, 0.2, 0.3]


def test_foreign_event_is_rejected():
    sim = Simulation()
    runtime = BlockingRuntime(sim)
    other = Simulation().env

    def controller():
        runtime.wait(other.timeout(1))

    event = runtime.spawn(controller)
    with pytest.raises(ValueError, match="different simulation"):
        sim.run(until=event)
