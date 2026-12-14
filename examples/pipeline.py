"""Stream simulated inference outputs through a bounded store into training."""

from __future__ import annotations

import argparse
import json
from collections import deque
from contextlib import nullcontext
from pathlib import Path

from gpu_cluster_sim import Device, Link, Simulation
from gpu_cluster_sim.calibration import TimingTable
from gpu_cluster_sim.inference import InferenceConfig, SGLangServer, VLLMServer
from gpu_cluster_sim.storage import MooncakeStore
from gpu_cluster_sim.training import FSDPConfig, LayerSpec, TrainingConfig, TrainingJob


def run_pipeline(args, trace=None):
    sim = Simulation(trace=trace)
    timings = TimingTable.from_csv(args.timings)
    workers = [Device(sim, f"trainer-{i}") for i in range(args.ranks)]
    servers = (
        workers[: args.tp]
        if args.colocate
        else [Device(sim, f"server-{i}") for i in range(args.tp)]
    )
    fabric = Link(sim, "fabric", bandwidth_Bps=25e9, latency_s=5e-6)
    disk = Link(sim, "nvme", bandwidth_Bps=3e9, latency_s=100e-6)
    store = MooncakeStore(
        sim,
        dram_capacity_bytes=args.dram_mib << 20,
        ssd_capacity_bytes=1 << 30,
        dram_link=Link(sim, "dram", bandwidth_Bps=50e9),
        ssd_link=disk,
    )
    adapter = VLLMServer if args.backend == "vllm" else SGLangServer
    server = adapter(
        sim,
        servers,
        InferenceConfig(
            tensor_parallel=args.tp,
            prefill_cost=timings.inference,
            decode_cost=timings.inference,
        ),
        name=args.backend,
    )
    job = TrainingJob(
        sim,
        [LayerSpec("embedding", 1_000_000), LayerSpec("decoder", 4_000_000)],
        devices=workers,
        collective_link=fabric,
        config=TrainingConfig(
            duration_model=timings.training,
            fsdp=FSDPConfig(world_size=args.ranks, enabled=args.ranks > 1),
        ),
    )

    def produce(i, length):
        ids = range(length)
        if isinstance(server, VLLMServer):
            results = yield server.generate([{"prompt_token_ids": ids}], {"max_tokens": 8})
            result = results[0]
        else:
            result = yield server.generate(input_ids=ids, sampling_params={"max_new_tokens": 8})
        tokens = result.prompt_tokens + len(result.output_tokens)
        key = f"batch/{i}"
        size = tokens * 32768
        yield fabric.transfer(size, "upload", key=key)
        yield store.put(key, size, metadata={"tokens": tokens})
        return key

    def controller():
        pending = deque()
        steps = tokens = 0
        lengths = iter(enumerate(args.lengths))
        while True:
            while len(pending) < args.window:
                item = next(lengths, None)
                if item is None:
                    break
                pending.append(sim.env.process(produce(*item)))
            if not pending:
                return steps, tokens
            key = yield pending.popleft()
            ref = yield store.get(key, restore=False)
            yield fabric.transfer(ref.size_bytes, "download", key=key)
            yield job.run(token_count=ref.metadata["tokens"])
            yield store.remove(key)
            steps += 1
            tokens += ref.metadata["tokens"]

    steps, tokens = sim.run(sim.env.process(controller()))
    return {
        "backend": args.backend,
        "virtual_seconds": sim.now,
        "steps": steps,
        "tokens": tokens,
        "fabric_bytes": fabric.bytes_transferred,
        "ssd_bytes": disk.bytes_transferred,
        "remaining_bytes": store.used_bytes,
        "gpu_busy_seconds": {d.name: d.busy_s for d in workers + servers},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["vllm", "sglang"], default="vllm")
    parser.add_argument("--timings", type=Path, default=Path(__file__).with_name("timings.csv"))
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--dram-mib", type=int, default=10)
    parser.add_argument("--lengths", type=int, nargs="+", default=[64, 128, 192, 256] * 2)
    parser.add_argument("--colocate", action="store_true")
    parser.add_argument("--trace", type=Path, help="Write JSON Lines events to a new file.")
    args = parser.parse_args()
    if min(args.ranks, args.window, args.tp, args.dram_mib, *args.lengths) < 1:
        parser.error("counts and capacities must be positive")
    if args.colocate and args.tp > args.ranks:
        parser.error("colocation requires at least one training rank per serving GPU")
    with args.trace.open("x", encoding="utf-8") if args.trace else nullcontext() as sink:

        def record(row):
            sink.write(json.dumps(row) + "\n")

        print(json.dumps(run_pipeline(args, record if sink else None), indent=2))


if __name__ == "__main__":
    main()
