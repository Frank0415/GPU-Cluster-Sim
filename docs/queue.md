# Local simulation queues

Run `gpu-sim-queue` or `python -m gpu_cluster_sim.queue` in the environment where you installed this package. Give it a new `--out` directory. By default it runs up to one child per CPU available to the current process. Use `-j` to limit concurrency for memory-heavy jobs. It sets OpenMP, OpenBLAS, MKL and NumExpr to one thread per child unless a job overrides them.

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
