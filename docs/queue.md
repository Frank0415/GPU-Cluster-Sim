# Local simulation queues

Run `gpu-sim-queue` or `python -m gpu_cluster_sim.queue` in the environment where you installed this package. Give it a new `--out` directory. Use `-j` to limit concurrent jobs, especially for memory-heavy workloads. By default the queue fills up to one slot per selected CPU.

## CPU allocation

On Linux, one job gets the entire pool. Multiple jobs split it into disjoint sets differing by at most one CPU. The queue interleaves CPUs ranked by kernel capacity to distribute faster cores across jobs. A replacement takes the freed slot. As the queue drains, it updates the affinity of remaining jobs, including threads and child processes in their original sessions. Use one queue invocation for jobs that should share a pool. Separate invocations allocate independently.

- `--cpus auto` respects an existing restricted affinity mask. On an unrestricted host with at least three capacity tiers (successive drops greater than 8% in Linux cpu_capacity), it leaves up to two CPUs from the lowest tier for other work. If capacity data is unavailable, it uses all allowed CPUs.
- `--cpus 0-13` requests exactly 14 logical CPUs. Use `--cpus all` for all allowed CPUs, or set `GPU_SIM_CPUS` to supply a default. Affinity changes apply only to the queue jobs. On systems without Linux affinity, only launch-time thread budgets apply.

```sh
gpu-sim-queue --cpus 0-13 -j 2 --manifest examples/queue.json --out traces/pairs
```

`SIM_CPU_IDS` and `SIM_CPU_COUNT` describe the initial allocation. The queue sets OpenMP, OpenBLAS, MKL and NumExpr thread counts to that share unless overridden in the manifest. For the live allocation use `os.sched_getaffinity(0)` or the `cpus` and `allocations` fields in `summary.json`. Running libraries with fixed thread pools do not automatically add workers. A single event clock is serial. Eligible single-threaded Linux jobs render independent report scenes in parallel using the affinity available at render time.

## Job inputs

Direct arguments are Python scripts or Bash scripts ending in `.sh`. They inherit the current directory. For different flags, interpreters or code versions, pass one or more `--manifest` files. The [example](../examples/queue.json) runs four parameter combinations plus a separate RAM-only control.

A manifest is a JSON list. Each job has an argument array `argv`, plus optional `name`, `cwd`, `env` and `matrix` fields. Paths in `cwd` are relative to the manifest, defaulting to its directory. Matrix axes expand as a Cartesian product in declaration order. Use separate jobs for models with different step counts. To compare two checkouts, give each a separate working directory and interpreter or Python path. The queue never changes Git branches.

```json
[
  {
    "name": "{model}-{mode}",
    "cwd": "runs/{model}",
    "argv": ["{python}", "run.py", "--mode", "{mode}", "--out", "{out}"],
    "env": {"MODEL": "{model}"},
    "matrix": {"model": ["small", "large"], "mode": ["baseline", "adaptive"]}
  }
]
```

Arguments go directly to the child without shell expansion. Run trusted manifests only. Within `argv`, `{python}` selects the queue's interpreter, `{job_dir}` is a unique numbered directory, and `{out}` is a fresh path named `result` inside it. The queue also supplies that path as `SIM_OUTPUT_DIR`. The child decides whether to create a file or directory. Scripts that hardcode a shared path still share it.

Watch the atomic `summary.json` for queued, running, done, failed or cancelled tasks and inspect `0000/run.log` for combined stdout and stderr. The queue continues after a child fails and exits with 1 if any failed. Interrupting the queue terminates its active children and cancels pending work. On POSIX, children run in separate process groups. Jobs do not share a virtual clock.

Open the queue's `index.html` to browse jobs, logs and available
[fingerprints](reports.md). Reload it to see new completions. For a custom
job, write its report to `{out}/report` to enable the links.
