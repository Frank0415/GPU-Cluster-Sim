import json
import os
import subprocess
import sys
from pathlib import Path


def run(out, *args):
    return subprocess.run(
        [sys.executable, "-m", "gpu_cluster_sim.queue", "--out", str(out), *args],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        capture_output=True,
        check=False,
        text=True,
        timeout=15,
    )


def test_slot_refill_and_job_isolation(tmp_path):
    # The first job cannot finish until the third starts in the second slot.
    (tmp_path / "job.py").write_text("""
import os, sys, time
from pathlib import Path
name=sys.argv[1]
if name=="first":
    until=time.monotonic()+5
    while not Path("third").exists():
        assert time.monotonic()<until
        time.sleep(.01)
if name=="third":
    Path("third").touch()
assert sys.argv[2] == os.environ["SIM_OUTPUT_DIR"]
Path(sys.argv[2]).write_text(name)
print(os.environ["OMP_NUM_THREADS"],os.environ["MODE"])
""")
    manifest = tmp_path / "jobs.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "name": "{case}",
                    "argv": ["{python}", "job.py", "{case}", "{out}"],
                    "env": {"MODE": "{case}"},
                    "matrix": {"case": ["first", "second", "third"], "n": [1]},
                }
            ]
        )
    )
    out = tmp_path / "out"
    r = run(out, "-j", "2", "--manifest", manifest)
    assert r.returncode == 0, r.stderr
    rows = json.loads((out / "summary.json").read_text())
    assert [row["name"] for row in rows] == ["first", "second", "third"]
    for row in rows:
        assert row["rc"] == 0 and row["state"] == "done"
        folder = out / row["directory"]
        assert (folder / "result").read_text() == row["name"]
        assert (folder / "run.log").read_text().strip() == "1 " + row["name"]


def test_script_failure_does_not_skip_next_job(tmp_path):
    script = tmp_path / "a script.py"
    script.write_text("print('ok')")
    fail = tmp_path / "bad.py"
    fail.write_text("raise SystemExit(7)")
    out = tmp_path / "logs"
    r = run(out, "-j", "1", fail, script)
    assert r.returncode == 1
    assert [x["rc"] for x in json.loads((out / "summary.json").read_text())] == [7, 0]
    assert run(out, script).returncode == 2


def test_validate_before_starting_jobs(tmp_path):
    m = tmp_path / "invalid.json"
    m.write_text('[{"argv":["echo","first"]},{"argv":"invalid"}]')
    out = tmp_path / "logs"
    assert run(out, "--manifest", m).returncode == 2
    assert not out.exists()


def test_cartesian_product_keeps_arguments_separate(tmp_path):
    from gpu_cluster_sim.queue import expand

    jobs = list(
        expand(
            [
                {
                    "name": "{group}-{size}",
                    "cwd": "{group}",
                    "matrix": {"group": ["old worktree", "new"], "size": [8, 48]},
                    "argv": ["{python}", "model.py", "--batch", "{size}", "--out", "{out}"],
                    "env": {"MODEL": "{group}"},
                }
            ],
            tmp_path,
        )
    )
    assert len(jobs) == 4
    assert jobs[0].cwd == tmp_path / "old worktree"
    assert jobs[0].env["MODEL"] == "old worktree"
    assert [j.argv[3] for j in jobs] == ["8", "48", "8", "48"]


def test_sigterm_cancels_running_and_waiting_jobs(tmp_path):
    import time

    import pytest

    if os.name != "posix":
        pytest.skip("process signals require POSIX")
    out = tmp_path / "group"
    script = tmp_path / "sleeper.py"
    script.write_text("import time; time.sleep(30)")
    with subprocess.Popen(
        [
            sys.executable,
            "-m",
            "gpu_cluster_sim.queue",
            "-j",
            "1",
            "--out",
            str(out),
            str(script),
            str(script),
        ],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    ) as proc:
        deadline = time.monotonic() + 5
        while not (out / "summary.json").is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        proc.terminate()
        assert proc.wait(timeout=5) == 130
    rows = json.loads((out / "summary.json").read_text())
    assert [j["state"] for j in rows] == ["cancelled", "cancelled"]
    assert "pid" not in rows[1]
    with pytest.raises(ProcessLookupError):
        os.kill(rows[0]["pid"], 0)


def test_pipeline_queue_links_reports_and_logs(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples/pipeline.py"
    out = tmp_path / "suite"
    result = run(out, script)
    assert result.returncode == 0, result.stderr
    page = (out / "index.html").read_text()
    for name in ["0000/run.log", "0000/result/report/index.html", "0000/result/report/core.jsonl"]:
        assert name in page and (out / name).exists()
