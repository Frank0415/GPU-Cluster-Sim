# GPU Cluster Sim

GPU Cluster Sim runs Python workloads in virtual time. Devices schedule exclusive compute jobs. Links share bandwidth among overlapping transfers.

Install with Python 3.10 or newer and run the tests.

```sh
python -m pip install -e '.[test]'
python -m pytest
```

## Submit concurrent operations

```python
from gpu_cluster_sim import Device, Link, Simulation

sim = Simulation(trace=print)
gpus = [Device(sim, f"gpu{i}") for i in range(2)]
nic = Link(sim, "fabric", bandwidth_Bps=10_000_000_000)
sim.compute(gpus, 0.08, "forward")
nic.transfer(200_000_000, "prefetch")
sim.run()
assert sim.now == 0.08
```

Times are in seconds. Transfer sizes are in bytes. Bandwidth is in bytes per second.
