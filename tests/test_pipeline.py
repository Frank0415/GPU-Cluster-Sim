import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(path, *args):
    result = subprocess.run(
        [sys.executable, "examples/pipeline.py", "--trace", str(path), *args],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    return json.loads(result.stdout)


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_stream_repeats_and_drains(tmp_path, backend):
    trace = tmp_path / "first.jsonl"
    other = tmp_path / "second.jsonl"
    args = ["--backend", backend]
    result = run(trace, *args)
    assert result == run(other, *args)
    assert trace.read_bytes() == other.read_bytes()
    records = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [r["step"] for r in records if r["kind"] == "train_step_complete"] == list(range(8))
    assert result["steps"] == 8
    assert result["tokens"] == 1344
    assert result["fabric_bytes"] == 1344 * 32768 * 2 + 8 * 3 * 5_000_000 * 2
    assert result["ssd_bytes"] > 0
    assert result["remaining_bytes"] == {"dram": 0, "ssd": 0}
    assert max(result["gpu_busy_seconds"].values()) <= result["virtual_seconds"]


def test_one_shared_device_and_small_window(tmp_path):
    result = run(tmp_path / "trace", "--colocate", "--ranks", "1", "--window", "1")
    assert len(result["gpu_busy_seconds"]) == 1
    assert result["ssd_bytes"] == 0
    assert result["fabric_bytes"] == 1344 * 32768 * 2
