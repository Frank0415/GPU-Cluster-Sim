import json
import random

import pytest

from gpu_cluster_sim.core import Device, Link, Simulation


def test_disjoint_work_can_bypass_a_queued_gang():
    trace = []
    sim = Simulation(trace=trace.append)
    a, b, c = [Device(sim, name) for name in "abc"]
    a.run(2, "single")
    sim.compute([a, b], 3, "group")
    after = b.run(1, "after")
    other = c.run(1, "independent")
    sim.run(until=other)
    assert sim.now == 1
    sim.run(until=after)
    assert sim.now == 6
    assert [d.busy_s for d in (a, b, c)] == [5, 4, 1]
    assert [e["queue_s"] for e in trace if e["kind"] == "compute.start"] == [0, 0, 2, 5]
    json.dumps(trace)


def test_transfer_shares_only_the_overlapping_interval():
    sim = Simulation()
    link = Link(sim, "nic", 10, latency_s=1)
    first = link.transfer(100, "read")
    sim.run(until=2)
    second = link.transfer(20, "write")
    sim.run(until=second)
    assert sim.now == 7  # start at 3, then 20 bytes at 5 B/s
    sim.run(until=first)
    assert sim.now == 13
    sim.run()
    assert sim.now == 13
    assert link.bytes_transferred == 120


def test_shared_link_conserves_work_and_repeats():
    def run():
        trace = []
        sim = Simulation(trace=trace.append)
        link = Link(sim, "link", 1.3e9)
        rng = random.Random(8)
        sizes = [rng.randrange(1, 10**8) for _ in range(500)]
        for n in sizes:
            link.transfer(n, "traffic")
        sim.run()
        assert sim.now == pytest.approx(sum(sizes) / 1.3e9)
        assert link.bytes_transferred == sum(sizes)
        return trace

    assert run() == run()


def test_invalid_inputs_and_unfinished_wait():
    sim = Simulation()
    d = Device(sim, "d")
    with pytest.raises(ValueError):
        d.run(-1, "x")
    with pytest.raises(ValueError):
        sim.compute([d, d], 1, "x")
    with pytest.raises(ValueError):
        sim.compute([Device(Simulation(), "x")], 1, "x")
    with pytest.raises(ValueError):
        Link(sim, "bad", 0)
    with pytest.raises(ValueError):
        Link(sim, "ok", 1).transfer(-1, "x")
    with pytest.raises(RuntimeError):
        sim.run(until=sim.env.event())


def test_simultaneous_gang_release_preserves_submission_order():
    events = []
    sim = Simulation(trace=events.append)
    a, b, c = [Device(sim, x) for x in "abc"]
    sim.compute([c, b, a], 1, "leader")
    sim.compute([a, b], 2, "pair")
    c.run(1, "single")
    sim.compute([b, c], 1, "join")
    sim.run()
    assert [(r["op"], r["time_s"]) for r in events if r["kind"] == "compute.start"] == [
        ("leader", 0),
        ("pair", 1),
        ("single", 1),
        ("join", 3),
    ]
    assert sim.now == 4
    assert [d.busy_s for d in (a, b, c)] == [3, 4, 3]
