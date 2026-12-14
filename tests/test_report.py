import gzip
import json
import xml.etree.ElementTree as ET

import pytest

from gpu_cluster_sim import Device, Link, Simulation
from gpu_cluster_sim.report import Report, Signal, shifts
from gpu_cluster_sim.storage import TieredStore


def test_weighted_utilization_and_noise_rejection():
    sig = Signal()
    sig.set(0.25, 1)
    sig.set(1.25, 0)
    assert sig.bins(0, 2, 2) == pytest.approx([0.75, 0.25])
    assert list(shifts([0.42, 0.4, 0.38, 0.95, 0.44, 0.38, 0.4, 0.4], 0.25)) == []
    assert list(shifts([0] * 6 + [1] + [0] * 6, 0.25)) == []
    assert list(shifts([0.1] * 3 + [0.5] + [0.9] * 4, 0.25)) == [(3, 0.1, 0.9)]


def test_link_union_and_sustained_change(tmp_path):
    with Report(tmp_path / "run", window_s=1) as report:
        sim = Simulation()
        gpu = Device(sim, "gpu0")
        link = Link(sim, "link", 10)
        sim.run(until=5)
        gpu.run(6, "prefill")
        link.transfer(30, "send")
        link.transfer(30, "send")
        sim.run()
    for name in ("link link", "GPU pool", "serve"):
        (change,) = [e for e in report.core if e["label"] == name]
        assert change["before"] == 0
        assert change["after"] == 1
        assert change["time_s"] == pytest.approx(5)
    assert report.links["link"].integral(sim.now) == 6


def test_log_and_contexts_cover_every_event_without_altering_trace(tmp_path):
    folder = tmp_path / "report"
    events = []
    with Report(folder, context_s=0.1) as report:
        sim = Simulation(trace=events.append)
        gpu = Device(sim, "G<&>")
        store = TieredStore(sim, dram_capacity_bytes=10, ssd_capacity_bytes=10)
        sim.run(store.put("a", 10))
        sim.run(gpu.run(3, "switch", edge="A->B"))
        sim.run(store.put("b", 10))
        sim.run(store.remove("a"))
        sim.run(store.remove("b"))
        report.marker("phase", "</script><img>")
    with gzip.open(folder / "full.jsonl.gz", "rt") as stream:
        log = list(map(json.loads, stream))
    assert [r for r in log if r["kind"] not in ("marker", "cache_level")] == events
    assert json.loads((folder / "report.json").read_text())["entries"] == len(log)
    core = list(map(json.loads, (folder / "core.jsonl").read_text().splitlines()))
    assert [r["time_s"] for r in core] == sorted(r["time_s"] for r in core)
    (switch,) = [r for r in core if r["kind"] == "switch"]
    assert (switch["time_s"], switch["end_s"], switch["label"]) == (0, 3, "A->B")
    assert {r["label"] for r in core if r["kind"] == "cache_full"} == {
        "Store 1 DRAM",
        "Store 1 SSD",
    }
    page = (folder / "index.html").read_text()
    assert "</script><img>" not in page
    assert page.count("data-view=") == len(core)
    assert len(list(folder.glob("scene*.svg"))) == 2
    for chart in folder.glob("*.svg"):
        assert ET.parse(chart).getroot().tag.endswith("svg")
    assert sim.report is None
    assert Simulation().report is None


def test_capacity_hysteresis_and_failure_report(tmp_path):
    with pytest.raises(RuntimeError, match="failure"), Report(tmp_path / "run") as report:
        Simulation()
        for n in (98, 99, 100, 97, 100, 89, 100):
            report.level("pool", n, 100)
        raise RuntimeError("failure")
    assert [e["kind"] for e in report.core] == ["cache_high", "cache_full", "cache_full", "failure"]


def test_empty_and_existing_folder(tmp_path):
    with Report(tmp_path / "run"):
        Simulation()
    assert (tmp_path / "run" / "overview.svg").exists()
    with pytest.raises(FileExistsError), Report(tmp_path / "run"):
        Simulation()
    assert Simulation().report is None


def test_queue_scene_workers_match_serial_output(tmp_path, monkeypatch):
    import os
    import sys

    if sys.platform != "linux" or len(os.sched_getaffinity(0)) < 2:
        pytest.skip("requires two Linux CPUs")
    for mode in ["serial", "queued"]:
        if mode == "serial":
            monkeypatch.delenv("SIM_CPU_COUNT", raising=False)
        else:
            monkeypatch.setenv("SIM_CPU_COUNT", "2")
        with Report(tmp_path / mode, context_s=0.5) as report:
            sim = Simulation()
            gpu = Device(sim, "gpu")
            for step in range(3):
                sim.run(gpu.run(3, "forward"))
                report.marker("step", str(step))
    for name in ["overview.svg", "scene-001.svg", "scene-002.svg", "scene-003.svg", "index.html"]:
        assert (tmp_path / "serial" / name).read_bytes() == (
            tmp_path / "queued" / name
        ).read_bytes()
