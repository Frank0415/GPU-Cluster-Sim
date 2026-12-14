# Use measured timings

The [example CSV](../examples/timings.csv) contains **synthetic** values. Replace them with measurements for one device type, model and parallel configuration.

```python
from gpu_cluster_sim.calibration import TimingTable

table = TimingTable.from_csv("examples/timings.csv")
assert table.duration("prefill", 1024) == 0.014
```

Each row records an operation, a count of work units and the service time in seconds. Exclude queueing, communication and data loading if you simulate them separately. Repeated samples at the same size become one median. The table interpolates linearly between sizes and clamps to the closest endpoint outside that range.

| Operation | Unit |
| --- | --- |
| prefill | Prompt token across the batch |
| decode | Output token in one decode iteration |
| forward, backward | Token per rank in one microbatch for one layer |
| optimizer | Token in the global step |

Use a name such as `forward/embedding` to override the generic forward curve for one layer. Missing operations raise `KeyError`. For context length, batch shape or topology as additional variables, supply your own cost function.
