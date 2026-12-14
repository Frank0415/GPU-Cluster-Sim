# Training steps

`TrainingJob.run(token_count=n)` queues one optimizer step. A job processes steps in submission order. It divides the global token count across microbatches and ranks. Extra tokens go to earlier ranks in earlier microbatches.

```python
from gpu_cluster_sim import Link, Simulation
from gpu_cluster_sim.training import FSDPConfig, LayerSpec, TrainingConfig, TrainingJob

sim = Simulation()
fabric = Link(sim, "fabric", bandwidth_Bps=50e9)
job = TrainingJob(
    sim,
    [LayerSpec("block", parameters=1_000_000)],
    config=TrainingConfig(fsdp=FSDPConfig(world_size=2), compute_tflops=60),
    collective_link=fabric,
)
sim.run(job.run(token_count=4096))
assert fabric.bytes_transferred == 6_000_000
```

Each layer is one sharding group. The model gathers parameters before forward and again before backward if `reshard_after_forward` is true. It reduces and scatters gradients for trainable groups after each backward. Each phase waits for its slowest rank. Each collective transfers `(world_size - 1) * parameters * dtype_bytes` over the aggregate link. A single device or an omitted link has zero network cost. The model excludes communication overlap within a step, padding and per-hop latency.

For plain training, use `FSDPConfig(enabled=False)`. The default compute estimate assumes two forward FLOPs per parameter per token and twice that work for backward. The optimizer takes zero time unless you supply a duration model. A [timing curve](calibration.md) can replace these estimates. The callback receives `operation`, `layer`, `tokens` and `rank`. The optimizer receives the global token count and a null layer.

`TrainingJob.from_torch(sim, module, ...)` reads `module.named_parameters()` in order. Each named tensor becomes one group. Frozen weights still participate in compute and gathers. The model skips gradient transfers for those weights. Use explicit layer groups to represent a different wrapping policy. This adapter reads shapes and gradient flags. It does not execute autograd, CUDA or NCCL.
