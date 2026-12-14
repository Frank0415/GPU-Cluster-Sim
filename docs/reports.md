# Read a simulation fingerprint

Run `python examples/pipeline.py --report traces/first` and open
`traces/first/index.html`. Choose a category at the top, then select an
event to see the surrounding activity. The red cursor marks the selected time
in both views. The charts are embedded in the HTML. Keep the report directory
together for links to the full log and individual SVGs.

In a queue the pipeline example uses `SIM_OUTPUT_DIR/report` automatically.
The queue's `index.html` links to each available report and its process log.
Other scripts can attach a report to one simulation as follows.

```python
from gpu_cluster_sim import Device, Simulation
from gpu_cluster_sim.report import Report

with Report("traces/example", window_s=1, context_s=5) as report:
    sim = Simulation()
    device = Device(sim, "gpu0")
    sim.run(device.run(10, "prefill"))
    report.marker("phase", "Warm-up complete")
    sim.run(device.run(2, "switch", edge="serve -> train"))
    report.level("buffer", used=32, capacity=32)
    sim.run(device.run(12, "forward"))
```

Use a fresh directory. Reports stream every event to `full.jsonl.gz`.
The existing trace callback still receives its original events.
`core.jsonl` is a chronological index, `report.json` contains thresholds
and counts, and `overview.svg` shows the entire virtual clock. Nearby events
share a `scene-NNN.svg`. The default context includes 1/30 of the run on
either side. Switch scenes include the entire switch.

## Signals

- Each GPU row shows its dominant operation per display bin. Color strength
  represents the time busy, including warm-up and switching. The GPU pool
  divides active device-seconds by device count and elapsed time. Serving and
  training changes use the same denominator. These are simulated occupancies.
- Link activity measures the union of transfer intervals including startup
  latency. Two simultaneous flows do not count twice. It does not measure
  bandwidth saturation.
- The tiered store records bytes at reservation and release, including
  temporary copies in transit. Custom levels are held until the next update.
  A pressure episode starts at 98% and records a separate full event at
  100%. It rearms below 90%. The full log retains each individual update.
- Switch times come from compute start and completion. Custom markers use
  the current clock. Utilization changes are estimates. By default the
  detector divides the run into 120 equal time windows. It compares the
  medians of three complete windows on each side of a transition bin,
  requiring a difference of at least 25 percentage points and separation
  between the two ranges of at least half that threshold. It interpolates
  the change time inside the transition bin and skips three bins before
  testing another change on the same signal. Isolated spikes do not qualify.

Use `--window-s 10 --context-s 60 --change 0.30` to set the bin width,
context radius and minimum sustained change. Choose a window long enough
to include several normal scheduling cycles. At least seven complete bins
are needed for utilization detection. Use distinct device and link names.
Logging and chart generation take host time without advancing virtual time.
