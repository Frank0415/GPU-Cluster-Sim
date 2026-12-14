"""Run independent local scripts concurrently, with one process per simulation."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import signal
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from .fingerprint import queue_index


@dataclass
class Job:
    name: str
    argv: list[str]
    cwd: Path
    env: dict[str, str]


def expand(entries, root: Path):
    """Expand only named placeholders. Leave other braces in script arguments intact."""
    if not isinstance(entries, list) or not entries:
        raise ValueError("expected a nonempty JSON list of jobs")
    for entry in entries:
        if not isinstance(entry, dict):
            raise TypeError("expected a job object")
        for field in ("name", "cwd"):
            if field in entry and not isinstance(entry[field], str):
                raise TypeError(f"{field} must be a string")
        argv = entry.get("argv")
        matrix = entry.get("matrix", {})
        env = entry.get("env", {})
        if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
            raise ValueError("argv must be a nonempty list of strings")
        if not isinstance(matrix, dict) or not all(
            isinstance(options, list) and options for options in matrix.values()
        ):
            raise ValueError("each matrix axis must be a nonempty list")
        if not isinstance(env, dict) or not all(isinstance(v, str) for v in env.values()):
            raise ValueError("env must map variable names to strings")
        if matrix.keys() & {"out", "python", "job_dir"}:
            raise ValueError("reserved matrix axis")
        for combination in itertools.product(*matrix.values()):
            params = dict(zip(matrix, combination))

            def render(text, values=params):
                for key, value in values.items():
                    text = text.replace("{" + key + "}", str(value))
                return text

            yield Job(
                render(entry.get("name", Path(argv[0]).name)),
                [render(a) for a in argv],
                root / render(entry.get("cwd", ".")),
                {key: render(value) for key, value in env.items()},
            )


def run(jobs: list[Job], output: Path, limit: int) -> int:
    if limit < 1:
        raise ValueError("job count must be positive")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    pending = deque(enumerate(jobs))
    active = {}
    rows = [{"name": j.name, "directory": f"{i:04d}", "state": "queued"} for i, j in pending]
    summary = output / "summary.json"
    defaults = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
    )

    def save():
        tmp = summary.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(summary)
        queue_index(output, rows)

    def finish(i, rc, started):
        state = "failed" if rc else "done"
        rows[i].update(state=state, rc=rc, seconds=time.monotonic() - started)
        print(f"[{i:04d}] {jobs[i].name} {state} rc={rc}", flush=True)

    print(f"{len(jobs)} jobs, up to {limit} concurrent, status in {summary}", flush=True)
    try:
        while pending or active:
            changed = False
            for i, (proc, started) in list(active.items()):
                rc = proc.poll()
                if rc is not None:
                    del active[i]
                    finish(i, rc, started)
                    changed = True
            while pending and len(active) < limit:
                i, job = pending.popleft()
                folder = output / rows[i]["directory"]
                folder.mkdir()
                dest = folder / "result"
                argv = [
                    a.replace("{out}", str(dest))
                    .replace("{job_dir}", str(folder))
                    .replace("{python}", sys.executable)
                    for a in job.argv
                ]
                env = {**defaults, **job.env, "SIM_OUTPUT_DIR": str(dest)}
                started = time.monotonic()
                with (folder / "run.log").open("xb") as log:
                    try:
                        proc = subprocess.Popen(
                            argv,
                            cwd=job.cwd,
                            env=env,
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=os.name == "posix",
                        )
                    except (OSError, ValueError) as exc:
                        log.write(str(exc).encode())
                        finish(i, 127, started)
                    else:
                        active[i] = (proc, started)
                        rows[i].update(state="running", pid=proc.pid)
                        print(f"[{i:04d}] {job.name} started pid={proc.pid}", flush=True)
                changed = True
            if changed:
                save()
            if active:
                time.sleep(0.05)
    except BaseException:
        for proc, _ in active.values():
            if proc.poll() is None:
                try:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGTERM)
                    else:
                        proc.terminate()
                except ProcessLookupError:
                    pass
        for i, (proc, started) in active.items():
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
                proc.wait()
            rows[i].update(
                state="cancelled", rc=proc.returncode, seconds=time.monotonic() - started
            )
        for row in rows:
            if row["state"] == "queued":
                row["state"] = "cancelled"
        save()
        raise
    return int(any(row["rc"] for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scripts", nargs="*", type=Path, help="Python scripts, or .sh files for bash"
    )
    parser.add_argument(
        "--manifest",
        action="append",
        default=[],
        type=Path,
        help="JSON list of commands and parameter grids (repeatable)",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1,
    )
    parser.add_argument("--out", type=Path, required=True, help="new log and results directory")
    args = parser.parse_args()
    if args.jobs < 1 or not (args.scripts or args.manifest):
        parser.error("provide scripts or a manifest and a positive job count")
    jobs = [
        Job(
            p.name,
            ["bash" if p.suffix == ".sh" else sys.executable, str(p.resolve())],
            Path.cwd(),
            {},
        )
        for p in args.scripts
    ]
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        for manifest in args.manifest:
            jobs.extend(
                expand(
                    json.loads(manifest.read_text(encoding="utf-8")),
                    manifest.resolve().parent,
                )
            )
        return run(jobs, args.out, args.jobs)
    except (TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    sys.exit(main())
