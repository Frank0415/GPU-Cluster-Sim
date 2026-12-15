"""Run two training batches while staging future inputs and compacting previous ones."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from gpu_cluster_sim import Device, Link, Simulation
from gpu_cluster_sim.activity import ActivityTrace
from gpu_cluster_sim.pipeline import Pipeline
from gpu_cluster_sim.projection import ProjectionWorker
from gpu_cluster_sim.storage import TieredStore
from gpu_cluster_sim.timing import HardwareTiming


def run(output: Path, *, shared: bool, seed: int) -> dict:
    names = [f"gpu{i}" for i in range(4)]
    with ActivityTrace(output, names) as trace:
        sim = Simulation(trace=trace)
        devices = [Device(sim, name) for name in names]
        store = TieredStore(sim, dram_capacity_bytes=16 << 20)
        hardware = HardwareTiming(sim, samples_per_second=50, inference_ratio=0.9, seed=seed)
        links = [Link(sim, f"rx{i}", 100 << 20) for i in range(2)]
        if shared:
            links[1] = links[0]
        pipeline = Pipeline(store, devices[:2], links, hardware, depth=2, workers=1)
        worker = ProjectionWorker(store, links[0], depth=2, headroom_bytes=1 << 20)

        def workload():
            yield hardware.infer(devices[2:], 8)
            refs = yield store.batch_put([(str(i), 1 << 20) for i in range(8)])
            first = [refs[:2], refs[2:4]]
            second = [refs[4:6], refs[6:]]
            yield pipeline.step(first, preview=second)
            for ref in refs[:2]:
                worker.offer(ref, ref.size_bytes // 2, reuse_read=True)
            yield pipeline.step(second)
            yield worker.drain()
            ledger = pipeline.finish(len(refs))
            yield store.batch_remove([ref.key for ref in refs])
            if any(store.used_bytes.values()):
                raise RuntimeError("storage did not drain")
            return {
                "fetch": asdict(ledger),
                "steps": [asdict(step) for step in pipeline.steps],
                "compaction": asdict(worker.stats),
                "virtual_seconds": sim.now,
            }

        return sim.run(sim.env.process(workload()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(run(args.out, shared=args.shared, seed=args.seed), indent=2))
