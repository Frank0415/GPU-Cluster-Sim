# GPU Cluster Sim

Run a Python scheduler against virtual GPUs, links, DRAM and SSDs. A SimPy clock jumps to the next event. Your code decides what to submit and when. Measured operation costs can change the timing without fixing the order of work.

The package runs on a CPU with Python 3.10 or newer. It needs no model weights, CUDA installation or running inference service.

## Run a pipeline

```sh
git clone https://github.com/Frank0415/GPU-Cluster-Sim.git
cd GPU-Cluster-Sim
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[sync,test]'
python examples/pipeline.py --backend vllm --trace events.jsonl
python examples/pipeline.py --backend sglang --tp 2 --ranks 4 --colocate
python -m pytest -q
```

The [example controller](examples/pipeline.py) submits up to four requests, stores each result and trains on the results in submission order. After an optimizer step it releases the object and submits another request. Inference uploads, training downloads and collectives share a link.

The default example finishes eight steps with 1,344 tokens. Both storage tiers end empty. Increase `--dram-mib` to 64 to avoid spills, or set `--window 1` to remove producer lookahead. Use a new path for each trace. Each JSON line records a virtual timestamp, event kind and operation fields.

Use `--no-ssd` or `--ssd-mib 0` for a DRAM-only run. Every result must fit in DRAM on its own, even with SSD enabled. The controller counts in-flight results against the window before starting inference.

If the window would exceed DRAM, the controller starts the next batch only when all earlier results could fit on SSD as whole objects. Otherwise it waits for training to release a batch. When the window spans both tiers, a future cache hit waits for earlier writes before publishing. This conservative policy can leave some storage unused.

```sh
python examples/pipeline.py --no-ssd --cached 0 2 --prefetch 2
python examples/pipeline.py --window 6 --prefetch 2 --trace reads.jsonl
```

`--cached` marks zero-based batch indices as precomputed. Those batches still incur a storage write and download but skip inference and upload. `--prefetch N` starts downloads for up to N future batches in the window while training consumes the current batch. The default is zero. Training always follows input order.

**The bundled timings are synthetic.** The two serving adapters use the same batching model. Their results cannot rank real inference engines. Supply a separate [timing CSV](docs/calibration.md) for each hardware and workload configuration.

## Connect a controller

Each operation returns a SimPy event. Share the same device or link object across clients to model contention. Resources with different instances are independent, even when their names match.

```python
from gpu_cluster_sim import Device, Link, Simulation

sim = Simulation(trace=print)
gpus = [Device(sim, f"gpu{i}") for i in range(2)]
nic = Link(sim, "fabric", bandwidth_Bps=10_000_000_000)


def controller():
    forward = sim.compute(gpus, 0.08, "forward")
    prefetch = nic.transfer(200_000_000, "prefetch")
    yield sim.env.all_of([forward, prefetch])
    return sim.now


assert sim.run(until=sim.env.process(controller())) == 0.08
```

Times are in seconds. Transfer sizes are in bytes. Compute acquires the entire GPU group together. Requests sharing a GPU follow submission order. A link charges each request its startup latency, then shares bandwidth equally among active transfers.

| Component | Supported behavior | Scope |
| --- | --- | --- |
| [Inference](docs/inference.md) | vLLM and SGLang request formats, continuous batching, KV reservation, tensor-parallel groups | Placeholder tokens, no engine internals |
| [Training](docs/training.md) | PyTorch module metadata, microbatches, FSDP gathers and gradient reduction | Phase barriers and aggregate traffic, no numerical training |
| [Storage](docs/storage.md) | Mooncake-style buffer calls, leases, spill and restore | Metadata and transfer costs, no payloads or native services |
| [Synchronous Python](docs/sync.md) | Inject a clock and blocking-style waits into existing control code | Explicit cooperative waits only |

Use `sim.run(until=completion)` when a workload must finish. SimPy raises if the event queue empties before that completion. A bare `sim.run()` stops when the queue empties, including when tasks are waiting on unsignaled events. For recurring timers, run to a virtual deadline and inspect the trace.

## Inspect native thread contention

Run `python examples/observe_host.py` to inspect real Python threads while virtual work proceeds. The optional [host observer](docs/host.md) separates lock waits, lock holds and thread CPU time. Use `live_snapshot()` for running calls and `drain()` for completed records. No host timing changes the simulation clock.

## Run independent scripts in parallel

```sh
gpu-sim-queue -j 4 --out traces/sweep --manifest examples/queue.json
gpu-sim-queue -j 2 --out traces/scripts examples/pipeline.py examples/observe_host.py
```

Use a new output directory for each invocation. The queue fills a slot as soon as a process finishes. Each task has its own log and exit status. See [local queues](docs/queue.md) for parameter grids, working directories and output paths.

A single simulation still advances one clock. The [optional replay index](docs/lookahead.md) speeds up repeated queries about future cache hits and memory demand.

## Inspect a run

Run `python examples/pipeline.py --report traces/first` and open
`traces/first/index.html`. Filter core events, inspect the global timeline
and jump to a local view around a switch, a full cache or a sustained
utilization change. The [report guide](docs/reports.md) describes the full
compressed log, event thresholds and per-device activity.

## Stream batches to individual ranks

The [streaming example](examples/streaming.py) combines sample-based hardware timing,
one bounded input queue per rank, binary interval recording and background compaction.
Run it from the repository root with a fresh output directory.

```sh
python examples/streaming.py --out traces/independent
python examples/streaming.py --shared --out traces/shared
python examples/scaling.py
```

The first two runs use the same workload and seed. Compare the exposed fetch time
of each step and the completed byte counts. The [streaming guide](docs/streaming.md)
explains the timing assumptions, trace format and cleanup checks.
