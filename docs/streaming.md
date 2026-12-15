# Streaming workloads

The [example](../examples/streaming.py) uses only the simulator and the standard
library. It generates synthetic work, issues eight reads across two ranks and
compacts two objects while the second training step runs. No weights, network
services or device runtime are needed.

## Keep hardware timing separate from policy

Construct `HardwareTiming` at the experiment boundary. The single-device base
rate is measured in training samples per second. For a batch of size B,
a group of T inference devices takes B / (base × inference_ratio × T) seconds.
A synchronized update on D training devices takes
B / (base × D × (1 − alpha × (D − 1))) seconds. The default alpha is 0.015.
Widths that would give nonpositive efficiency are rejected.

Each operation gets one multiplier shared by the whole group. Independent
seeded streams combine a sinusoidal drift of 1.2% and uniform noise of
up to 1.8%, clipped to [0.97, 1.03]. The periods are 4,000 inference calls
and 1,200 training calls. Use `jitter=False` for a deterministic scaling check.

`infer(devices, samples)` and `train(devices, samples)` return completion
events. Supply only observed counts, timings and ordinary resource state
to a scheduling policy. Keep the timing object and experiment parameters
in the execution layer. The model does not patch a scheduler or export
its rates in events. The [scaling example](../examples/scaling.py) measures
throughput after each independent simulation finishes.

## Ordered delivery

Pass a sequence of rank assignments to `Pipeline.step`. Each assignment
is a nonempty sequence of published storage pointers. Ranks can have
different counts. Supply one receive link per rank, or repeat the same
link object to model contention. The pipeline uses the first D devices
and links when D ranks participate.

- `depth` bounds issued but unconsumed fetches per rank, including speculative
  reads. `workers` bounds concurrent fetches per rank. Each read acquires a
  lease, checks the generation and size, and releases the lease after transfer.
- `preview` specifies at most one future step. Its reads can overlap training.
  The next assignment must match by rank, order, key, generation and size.
  To switch assignments, yield `pipeline.drain()` between steps. This waits
  for issued work and charges it to the discard counter. Unissued entries
  never count as transfers.
- `Step.exposed_s` is the time until all ranks have their inputs, including
  optional handoff delays. The per-rank wait counters exclude those delays.
  Call `pipeline.finish(expected)` with the expected number of sample visits.
  It checks that no preview remains, all handed samples were trained, and
  issued equals handed plus discarded. Storage removal remains the caller's job.

Use `PrefetchCursor.advance` when a producer needs to scan past hits.
The caller supplies an eligibility test and a nonblocking submission function.
The cursor limits both positions examined and submissions accepted in one turn,
even when work finishes immediately. A refusal leaves the cursor at that
position. Call `rewind(position)` after eviction or asynchronous rejection.

## Background storage

`ProjectionWorker.offer(pointer, size_bytes)` queues a smaller representation
without waiting for a transfer. The queue depth includes the active copy.
An accepted offer can still be declined at execution. `scan` only visits
candidates while demand is idle. It does not install a periodic timer.

The worker reserves the full replacement size alongside the source in DRAM,
leaving the requested headroom. It does not spill unrelated objects to make
room. A background copy charges a source read and both directions of link
traffic. Pass `reuse_read=True` only when the caller already fetched the source.
The final generation check and replacement are atomic. A competing overwrite,
removal, spill or reader can prevent publication. The old pointer becomes
stale on success. Look up the new pointer before the next read.

Yield `worker.drain()` before teardown. Transfer errors release temporary
capacity, cancel the remaining offers and propagate to the caller. The worker
tracks completions, declines, failures, cancellations and bytes saved. The
model accounts for sizes and transfers without transforming real data.

## Binary intervals

Use `ActivityTrace(directory, device_names)` as a context manager and pass
it as `Simulation(trace=...)`. Close the context before reading the files.
Device names must be unique. Records are little-endian, packed without
alignment padding and written in completion order.

| File | Format | Fields |
| --- | --- | --- |
| `activity.bin` | `<ddBB` for up to 8 devices, `<ddBQ` for 9–64 | Start and end in virtual seconds, operation code, device mask |
| `fetch.bin` | `<ddQ` | Start and end in virtual seconds, bytes for completed transfers named `fetch` |
| `ops.json` | JSON | Operation name to code, up to 256 operations |
| `devices.json` | JSON | Device name to one-bit mask in constructor order |

Each group compute interval occupies one record. Count its duration once
for each set bit when calculating per-device utilization. For a full event
log and linked timeline, nest the simulation inside a [report](reports.md)
using a separate output directory.
