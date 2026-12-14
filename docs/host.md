# Observe Python threads alongside a simulation

Run `python examples/observe_host.py` to pause a writer inside a real lock, start a reader and advance an independent virtual GPU by 0.08 seconds. Before the supervisor releases the writer, both calls are active and the completed trace is empty. After release, the reader returns 42 and four spans appear.

**An empty completed trace can mean a worker is stuck.** A successful acquisition only publishes its lock span after release. Use a separate supervisor to sample ongoing work. A timeout on a future does not stop a thread. The example bounds the injected wait and releases it in a `finally` block. For code that can block forever, supervise a separate process.

## Wrap a lock before starting workers

```python
import threading
from concurrent.futures import ThreadPoolExecutor

from gpu_cluster_sim.host import HostObserver

obs = HostObserver(stack_threshold_ns=10_000_000)
lock = obs.wrap_lock("index", threading.RLock())


def update():
    with obs.measure("batch", units=4), lock:
        with lock:
            return 4


with ThreadPoolExecutor(max_workers=1) as pool:
    future = obs.submit(pool, "update", update)
    assert future.result(timeout=5) == 4

assert obs.method_stats("batch")["units"] == 4
```

Pass an existing native lock to `wrap_lock`. Give every participant the same wrapper. Use `with lock` or pair `acquire()` and `release()` on the same thread. Recursion on an RLock produces one outer hold. The wrapper does not support cross-thread release or the private RLock operations used by `threading.Condition`.

Use a caller-owned `ThreadPoolExecutor`. `submit` measures execution on the worker, excluding time in the executor queue. A failed call records zero completed units and propagates the exception through the future. Keep native waits, `future.result()` and executor shutdown outside the SimPy loop. Workers must not mutate the SimPy environment. OS scheduling and the GIL affect host measurements. They do not set virtual time.

## Inspect a stall

Call `obs.live_snapshot()` from a supervisor outside observed locks. It samples only active calls submitted through this observer. It excludes queued jobs, other observers and calls that finish during sampling. It uses Python's `sys._current_frames()` to look up participating threads. Each row gives the task name, PID, thread identity, host sample time and up to 12 locations, most recent first. Locations contain file basenames, lines and function names. The observer never formats source lines, arguments or local values. Choose non-sensitive task and thread names.

Live samples do not enter the completed trace. Calls made directly under `measure` still produce completed spans, but only `submit` registers a worker for live sampling.

## Interpret completed spans

`obs.snapshot()` copies retained rows in publication order. Each row includes `clock="host"`, a name, process and thread identity, and timestamps from `perf_counter_ns()`. CPU deltas use `thread_time_ns()`. Threads can publish in a different order than they finish.

| Record | Fields |
| --- | --- |
| `host.lock` | `wait_ns` and `wait_cpu_ns` cover acquisition. `hold_ns` and `hold_cpu_ns` cover the outer critical section up to release. Failed acquisitions have zero hold. |
| `host.method` | `wall_ns`, `cpu_ns`, `ok` and successful `units`. Nested measurements overlap. |

Default blocking acquisition tries the native lock without blocking first. `contended=True` means that probe missed or acquisition failed. A successful timed acquisition has unknown contention. Instrumentation adds overhead and the probe can affect scheduling.

The stack threshold applies to either wait or hold separately, or to method wall time. By default stack capture is off. The observer defers publication until the measuring thread releases its last wrapped lock. **A completed stack identifies the publication site.** It cannot tell which line inside the critical section took time. A failed stack sample sets `stack_unavailable`.

High wall time with low thread CPU suggests waiting, I/O or descheduling. High CPU can reflect useful work, a busy loop or garbage collection. Compare live locations, peer wait times and business invariants before assigning a cause. For example, assert that two read-only capacity probes leave the same inventory. A fast call can still corrupt state.

`obs.method_stats(name)` reports the retained calls for one name. CPU fraction divides summed thread CPU by summed call wall time. Throughput divides successful units by the interval between the earliest start and latest finish, including gaps. Failed calls contribute elapsed time. Missing names raise `KeyError`. A zero denominator yields `None`.

## Export and limit memory

The default buffer retains the latest 65,536 published records per observer. Set `max_records` to a smaller limit or use `None` for an unbounded buffer. `obs.dropped` counts overwritten rows and publication failures. The limit excludes in-progress measurements and records deferred inside nested critical sections.

For a short run, `obs.write_jsonl(path)` creates a new file. Pass `virtual_events=events` with records from `Simulation(trace=events.append)` to export both domains. Virtual rows come first with `clock="virtual"` and `time_s`. Host rows follow in nanoseconds. The clocks have no shared origin.

For a long run, call `obs.drain()` periodically from one supervisor and once after all workers finish. It swaps the buffer and returns the detached rows. Write those rows outside the workers. Drained rows no longer contribute to `snapshot()`, `method_stats()` or `write_jsonl()`. Check the cumulative drop count before reporting totals.
