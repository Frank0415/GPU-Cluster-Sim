import pytest

from gpu_cluster_sim import Link, Simulation
from gpu_cluster_sim.storage import MooncakeStore, TieredStore


def test_concurrent_admission_waits_for_publication():
    sim = Simulation()
    ram = Link(sim, "ram", 10)
    disk = Link(sim, "ssd", 5)
    store = TieredStore(
        sim, dram_capacity_bytes=10, ssd_capacity_bytes=30, dram_link=ram, ssd_link=disk
    )
    writes = store.batch_put([("a", 10), ("b", 10)])
    for _ in range(100):
        if writes.processed:
            break
        sim.env.step()
    assert writes.processed
    assert sim.now == 4
    assert store.used_bytes == {"dram": 10, "ssd": 10}
    assert store.objects["a"].tier == "ssd"
    sim.run(store.batch_get(["a", "a"]))
    assert store.used_bytes == {"dram": 10, "ssd": 10}
    assert store.objects["a"].tier == "dram"
    assert disk.bytes_transferred == 30


def test_lease_blocks_spill_and_remove_until_release():
    sim = Simulation()
    store = TieredStore(sim, dram_capacity_bytes=8, ssd_capacity_bytes=32)
    sim.run(store.put("a", 8))
    sim.run(store.acquire("a", lease_s=5))
    with pytest.raises(RuntimeError):
        sim.run(store.put("b", 8))
    assert sim.run(store.remove("a")) is False
    removed = store.remove("a", wait=True)
    sim.run(until=2)
    sim.run(store.release("a"))
    assert sim.run(removed)
    assert sim.now == 5
    assert store.used_bytes == {"dram": 0, "ssd": 0}


def test_failed_overwrite_preserves_generation_and_metadata():
    sim = Simulation()
    store = TieredStore(sim, dram_capacity_bytes=8)
    old = sim.run(store.put("a", 8, metadata={"length": 2}))
    with pytest.raises(RuntimeError):
        sim.run(store.put("a", 9))
    assert sim.run(store.get("a")) == old
    assert sim.run(store.put("a", 5)).generation == 2
    assert store.used_bytes["dram"] == 5
    assert sim.run(store.put("a", 7)).generation == 3
    assert store.used_bytes["dram"] == 7


def test_batch_buffers_are_opaque_and_keep_input_order():
    sim = Simulation()
    store = MooncakeStore(sim, dram_capacity_bytes=10, dram_link=Link(sim, "ram", 10))
    assert sim.run(store.batch_put_from(["a", "b"], [None, 0], [7, 3])) == [0, 0]
    assert sim.run(store.batch_get_into(["a", "b"], [object(), 0], [9, 3])) == [7, 3]
    assert sim.now == pytest.approx(2)
    with pytest.raises(ValueError):
        sim.run(store.get_into("a", None, 6))
    assert sim.run(store.batch_remove(["a", "b"])) == [True, True]
    with pytest.raises(KeyError):
        sim.run(store.get("a"))


def test_storage_queue_depth_limits_concurrency():
    trace = []
    sim = Simulation(trace=trace.append)
    store = TieredStore(
        sim, dram_capacity_bytes=100, dram_link=Link(sim, "ram", 10, 1), dram_concurrency=1
    )
    sim.run(store.batch_put([("a", 10), ("b", 10)]))
    assert sim.now == 4
    assert [e["time_s"] for e in trace if e["kind"] == "transfer.start"] == [0, 2]
