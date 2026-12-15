"""Measure aggregate sample rates after running independent virtual workloads."""

from gpu_cluster_sim import Device, Simulation
from gpu_cluster_sim.timing import HardwareTiming


def measure(width, batch, role, iterations=512):
    sim = Simulation()
    devices = [Device(sim, str(i)) for i in range(width)]
    hardware = HardwareTiming(sim, samples_per_second=100, inference_ratio=0.8, seed=width)
    execute = hardware.infer if role == "inference" else hardware.train

    def workload():
        for _ in range(iterations):
            yield execute(devices, batch)

    sim.run(sim.env.process(workload()))
    return iterations * batch / sim.now


if __name__ == "__main__":
    print("role,width,batch,samples_per_second")
    for role in ("inference", "training"):
        for width in (1, 2, 4, 6, 8):
            for batch in (16, 48):
                print(role, width, batch, f"{measure(width, batch, role):.3f}", sep=",")
