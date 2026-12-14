# Run a synchronous controller

Install the optional dependency with `python -m pip install -e '.[sync]'`.
Pass the controller a clock and a function for each blocking operation.

```python
from gpu_cluster_sim import Device, Simulation
from gpu_cluster_sim.sync import BlockingRuntime


def controller(clock, submit):
    start = clock.monotonic()
    clock.sleep(1)
    submit()
    return clock.monotonic() - start


sim = Simulation()
gpu = Device(sim, "gpu0")
runtime = BlockingRuntime(sim)
submit = lambda: runtime.wait(gpu.run(2, "forward"))
assert runtime.run(controller, runtime, submit) == 3
```

Use `runtime.spawn(fn, *args)` for concurrent controllers. Each call returns a SimPy process. Wait for the group with `sim.run(until=sim.env.all_of(processes))`.

Only explicit waits yield control. Native locks, threads, file I/O and distributed operations still use the host. A blocking call to one of them can stop the entire simulation.
