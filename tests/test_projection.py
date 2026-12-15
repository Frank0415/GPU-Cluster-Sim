import pytest

from gpu_cluster_sim import Device, Link, Simulation
from gpu_cluster_sim.projection import ProjectionWorker
from gpu_cluster_sim.storage import TieredStore


def setup_worker(*, capacity=150, depth=1, headroom=0):
    sim = Simulation()
    store = TieredStore(sim, dram_capacity_bytes=capacity)
    ref = sim.run(store.put("raw", 100, metadata={"rows": 4}))
    link = Link(sim, "fabric", 100)
    worker = ProjectionWorker(store, link, depth=depth, headroom_bytes=headroom)
    return sim, store, ref, link, worker


@pytest.mark.parametrize("race", ["overwrite", "remove", "recreate", "reader", None])
def test_publication_is_atomic_and_never_replaces_a_newer_generation(race):
    sim, store, ref, link, worker = setup_worker()
    assert worker.offer(ref, 50)
    sim.run(Device(sim, "device").run(0.25, "train"))
    assert sim.now == 0.25
    assert store.free_bytes["dram"] == 0
    assert store.objects["raw"] == ref
    assert not worker.offer(ref, 50)
    if race == "overwrite":
        sim.run(store.put("raw", 80))
    if race in ("remove", "recreate"):
        sim.run(store.remove("raw"))
        if race == "recreate":
            sim.run(store.put("raw", 100))
    if race == "reader":
        sim.run(store.acquire("raw"))
    before = store.objects.get("raw")
    sim.run(worker.drain())
    assert sim.now == pytest.approx(1.5)
    assert worker.stats.active_s == pytest.approx(sim.now)
    assert link.bytes_transferred == 150
    assert worker.stats.submitted == worker.stats.peak == 1
    assert worker.stats.completed == int(race is None)
    assert worker.stats.declined == int(race is not None)
    if race is not None:
        assert store.objects.get("raw") == before
        assert store.used_bytes["dram"] == (before.size_bytes if before else 0)
    else:
        result = store.objects["raw"]
        assert result.generation == 2 and result.size_bytes == 50
        assert result.metadata == ref.metadata
        assert worker.stats.saved_bytes == 50
        assert store.used_bytes["dram"] == 50
        assert sim.run(store.put("raw", 80)).generation == 3


def test_no_headroom_no_transfer():
    sim, store, ref, link, worker = setup_worker(headroom=1)
    assert worker.offer(ref, 50)
    sim.run(worker.drain())
    assert store.objects["raw"] == ref
    assert store.free_bytes["dram"] == 50
    assert worker.stats.declined == 1
    assert link.bytes_transferred == 0


def test_scan_yields_to_demand_and_bounds_queued_work():
    sim, store, ref, link, worker = setup_worker(capacity=400, depth=2)
    more = sim.run(store.batch_put([("b", 100), ("c", 100)]))
    candidates = iter([(r, 50) for r in [ref, *more]])
    assert worker.scan(candidates, demand_pending=lambda: True) == 0
    assert worker.scan(candidates, demand_pending=lambda: False) == 2
    assert not worker.offer(more[-1], 50)
    sim.run(worker.drain())
    assert worker.stats.completed == 2
    assert worker.stats.peak == 2
    assert worker.offer(more[-1], 50, reuse_read=True)
    sim.run(worker.drain())
    assert worker.stats.saved_bytes == 150
    assert store.used_bytes["dram"] == 150
    assert link.bytes_transferred == 350


def test_transfer_failure_rolls_back_reservation(monkeypatch):
    sim, store, ref, link, worker = setup_worker(capacity=250, depth=2)
    queued = sim.run(store.put("queued", 100))

    def fail(*args, **kwargs):
        return sim.env.event().fail(OSError("transfer failed"))

    monkeypatch.setattr(link, "transfer", fail)
    worker.offer(ref, 50)
    assert worker.offer(queued, 50)
    with pytest.raises(OSError, match="transfer failed"):
        sim.run(worker.drain())
    assert store.objects["raw"] == ref
    assert store.free_bytes["dram"] == 50
    assert (worker.stats.failed, worker.stats.cancelled) == (1, 1)
    monkeypatch.undo()
    assert worker.offer(queued, 50)
    sim.run(worker.drain())
    assert worker.stats.completed == 1


def test_queued_work_does_not_pin_data_and_rechecks_versions():
    sim, store, ref, link, worker = setup_worker(capacity=300, depth=2)
    b = sim.run(store.put("second", 100))
    assert worker.offer(ref, 25)
    assert worker.offer(b, 25)
    new = sim.run(store.put("second", 80))
    sim.run(worker.drain())
    assert store.objects["second"] == new
    assert worker.stats.declined == 1
    assert link.bytes_transferred == 125
