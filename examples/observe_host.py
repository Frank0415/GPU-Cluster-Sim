"""Sample two real workers while an independent virtual GPU finishes a job."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor

from gpu_cluster_sim import Device, Simulation
from gpu_cluster_sim.host import HostObserver


def main():
    obs = HostObserver(stack_threshold_ns=10_000_000)
    lock = obs.wrap_lock("index", threading.RLock())
    entered, reading, release = threading.Event(), threading.Event(), threading.Event()

    def update():
        with lock:
            entered.set()
            if not release.wait(5):
                raise TimeoutError("supervisor did not release the writer")

    def lookup():
        reading.set()
        with lock:
            return 42

    sim = Simulation()
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            owner = obs.submit(pool, "update", update)
            if not entered.wait(5):
                raise TimeoutError("writer did not enter")
            reader = obs.submit(pool, "lookup", lookup)
            if not reading.wait(5):
                raise TimeoutError("reader did not start")
            sim.run(Device(sim, "gpu").run(0.08, "forward"))
            print("Virtual seconds", sim.now)
            print("Completed before release", len(obs.snapshot()))
            print("Active calls", json.dumps(obs.live_snapshot(), indent=2))
        finally:
            release.set()
        owner.result(timeout=5)
        print("Lookup result", reader.result(timeout=5))
    print("Completed after release", len(obs.snapshot()))
    print("Lookup statistics", obs.method_stats("lookup"))


if __name__ == "__main__":
    main()
