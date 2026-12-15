import json
import struct

import pytest

from gpu_cluster_sim import Device, Link, Simulation
from gpu_cluster_sim.activity import ActivityTrace
from gpu_cluster_sim.report import Report


@pytest.mark.parametrize("n,fmt", [(2, "<ddBB"), (8, "<ddBB"), (9, "<ddBQ"), (64, "<ddBQ")])
def test_trace_round_trip_with_report(tmp_path, n, fmt):
    folder = tmp_path / "activity"
    names = [f"d{i}" for i in range(n)]
    with Report(tmp_path / "report"), ActivityTrace(folder, names) as trace:
        sim = Simulation(trace=trace)
        a, b = Device(sim, names[0]), Device(sim, names[-1])
        link = Link(sim, "link", 10)
        sim.compute([a, b], 2, "both")
        b.run(1, "solo")
        link.transfer(10, "fetch")
        link.transfer(10, "other")
        sim.run()
    assert sim.now == 3
    ops = json.loads((folder / "ops.json").read_text())
    assert ops == {"both": 0, "solo": 1}
    assert json.loads((folder / "devices.json").read_text())[names[-1]] == 1 << (n - 1)
    assert list(struct.iter_unpack(fmt, (folder / "activity.bin").read_bytes())) == [
        (0, 2, 0, 1 | (1 << (n - 1))),
        (2, 3, 1, 1 << (n - 1)),
    ]
    assert struct.unpack("<ddQ", (folder / "fetch.bin").read_bytes()) == (0, 2, 10)


def test_reject_duplicate_names_and_existing_directory(tmp_path):
    with pytest.raises(ValueError):
        ActivityTrace(tmp_path, ["x", "x"])
    with pytest.raises(FileExistsError), ActivityTrace(tmp_path, ["x"]):
        pass
