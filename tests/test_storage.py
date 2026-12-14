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


@pytest.mark.parametrize("restore", [False, True])
def test_read_in_progress_can_spill_after_read_without_blocking_other_tier(restore):
    sim = Simulation()
    ram = Link(sim, "ram", 10)
    disk = Link(sim, "disk", 10)
    store = TieredStore(
        sim, dram_capacity_bytes=10, ssd_capacity_bytes=12, dram_link=ram, ssd_link=disk
    )
    sim.run(store.put("old", 10))
    read = store.get("old", restore=restore)
    pending = store.put("new", 10)

    # An unrelated write can finish during the read, even with an admission pending.
    sim.run(until=1.1)
    sim.run(store.put("other", 2, tier="ssd"))
    assert not read.triggered and not pending.triggered
    assert sim.run(pending).tier == "dram"
    assert read.value.tier == "dram"
    assert store.objects["old"].tier == "ssd"
    assert store.used_bytes == {"dram": 10, "ssd": 12}
    assert sim.now == pytest.approx(4)


def test_read_cannot_make_an_oversized_spill_fit():
    sim = Simulation()
    store = TieredStore(
        sim, dram_capacity_bytes=10, ssd_capacity_bytes=9, dram_link=Link(sim, "ram", 10)
    )
    sim.run(store.put("old", 10))
    read = store.get("old", restore=False)
    with pytest.raises(RuntimeError, match="insufficient dram"):
        sim.run(store.put("new", 1))
    assert not read.triggered
    assert sim.run(read).tier == "dram"
    assert store.used_bytes == {"dram": 10, "ssd": 0}


def test_concurrent_writers_recheck_space_after_shared_read():
    sim = Simulation()
    store = TieredStore(
        sim, dram_capacity_bytes=10, ssd_capacity_bytes=10, dram_link=Link(sim, "ram", 10)
    )
    sim.run(store.put("old", 10))
    read = store.get("old", restore=False)
    writes = store.batch_put([("one", 4), ("two", 6)])
    sim.run(writes)
    assert read.value.key == "old"
    assert store.used_bytes == {"dram": 10, "ssd": 10}
    assert store.objects["old"].tier == "ssd"


def test_spill_reserves_disk_bytes_without_blocking_independent_dram_write():
    sim = Simulation()
    store = TieredStore(
        sim, dram_capacity_bytes=12, ssd_capacity_bytes=10, ssd_link=Link(sim, "disk", 10)
    )
    sim.run(store.put("old", 10))
    pending = store.put("large", 10)
    sim.run(until=0.1)
    assert store.free_bytes == {"ssd": 0, "dram": 2}
    sim.run(store.put("small", 2))
    assert sim.now == 0.1
    assert sim.run(pending).tier == "dram"
    assert store.used_bytes == {"dram": 12, "ssd": 10}
