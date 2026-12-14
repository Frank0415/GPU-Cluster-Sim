# Forecast demand in repeated workloads

Install `pip install -e '.[lookahead]'` for NumPy support. Use a single owner for the index. Each epoch must contain the same unique keys once, in any order. Positions and epoch numbers start at zero.

```python
from gpu_cluster_sim.lookahead import ReplayIndex

index = ReplayIndex(["a", "b", "c", "b", "a", "c"], epoch_size=3)
index.update("a", ram=True, size_bytes=128)
index.update("b", disk=True, size_bytes=64)
assert index.supply(epoch=0, published=0).missing == 1
assert index.windows(0, 0, 2, fallback_bytes=32) == [(2, 0, 0, 0), (3, 1, 32, 0)]
index.update("a", ram=False)
```

Call `update` on admission, resize, spill, restore and removal. Clearing residency retains the known byte size. The index stores a position per key per epoch and uses dense arrays, trading memory and initialization time for fewer Python iterations. It does not change store contents, schedule transfers or charge host time to the simulation.

`supply` counts the published prefix and remaining RAM hits as ready. Pending captures without a RAM or disk copy still count as missing, even in the prefix. In-flight reads count as disk supply. `windows` reports cumulative visits, new misses, input bytes and reclaimable bytes from the cursor to each window boundary in the current epoch. The final window may be partial. Pending captures and published visits incur no new input. A resident entry can be reclaimed on last use, or when its next use is at or beyond the absolute `keep_before` cutoff. Byte totals must fit in signed 64-bit integers.
