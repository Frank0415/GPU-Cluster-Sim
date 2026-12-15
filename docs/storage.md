# DRAM and SSD storage

`MooncakeStore` is the Mooncake-style interface to `TieredStore`. Both names refer to the same event-driven model. The store tracks metadata, logical bytes and generations. It never dereferences a pointer or allocates a payload.

```python
from gpu_cluster_sim import Link, Simulation
from gpu_cluster_sim.storage import MooncakeStore

sim = Simulation()
store = MooncakeStore(
    sim,
    dram_capacity_bytes=64 << 20,
    ssd_capacity_bytes=1 << 30,
    dram_link=Link(sim, "memory", 40e9),
    ssd_link=Link(sim, "nvme", 3e9, latency_s=0.0001),
)
sim.run(store.batch_put([("a", 64 << 20), ("b", 64 << 20)]))
assert store.objects["a"].tier == "ssd"
assert sim.run(store.get("a")).tier == "dram"
```

Each method returns a SimPy event. Yield it in a workload or pass it to `sim.run` outside the event loop.

| Call | Completion value |
| --- | --- |
| `put(key, size_bytes)`, `get(key)` | A snapshot of the key, size, tier, generation, URI and metadata |
| `put_from(key, ptr, size_bytes)` | Zero on success |
| `get_into(key, ptr, size_bytes)` | Bytes read |
| `remove(key)` | True on removal, false for a missing or protected key |
| `acquire(key, lease_s=...)`, `release(key)` | A snapshot on acquire, a success flag on release |

Batch calls return results in input order. Failures raise Python exceptions. A batch can partially succeed. Buffer addresses are opaque. The simulator omits native status codes, replica routing, RDMA registration and checksums.

Writes reserve capacity before the transfer. Admission can spill several idle DRAM objects to SSD in least-recently-used order. A read restores its object by default. Use `get(key, restore=False)` to read directly from SSD. Restoration requires space for the original copy until the transfer completes. A capacity failure raises `RuntimeError`. Removal charges no payload transfer.

Operations on a key serialize. A lease protects an object until all readers release it and the deadline passes. Use `remove(key, wait=True)` to wait for both. Other operations can proceed on separate keys. When a DRAM read temporarily prevents a spill, admission waits for a transfer to finish and checks capacity again. It does not wait for readers to give up leases or for the caller to remove objects. Spills serialize, but unrelated operations with space available can proceed during reads and spills. Transfers overlap up to each tier's concurrency limit. A missing link gives that tier zero transfer cost.

Use [background compaction](streaming.md#background-storage) to stage a smaller
DRAM generation while readers and writers continue. Forced removal can bypass
a lease deadline after release, but cannot invalidate an active reader.
