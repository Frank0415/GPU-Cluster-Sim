"""CPU selection and placement for one local queue."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path


def _capacity(cpu: int) -> int:
    try:
        return int(Path(f"/sys/devices/system/cpu/cpu{cpu}/cpu_capacity").read_text())
    except (OSError, ValueError):
        return 0


def cpu_pool(spec: str = "auto") -> list[int]:
    """Return eligible CPUs in descending capacity order, respecting the caller's mask."""
    if not hasattr(os, "sched_getaffinity"):
        if spec not in ("auto", "all"):
            raise ValueError("explicit CPU masks require Linux CPU affinity")
        return list(range(os.cpu_count() or 1))
    allowed = os.sched_getaffinity(0)
    if spec not in ("auto", "all"):
        selected = set()
        for part in spec.split(","):
            first, _, last = part.partition("-")
            lo, hi = int(first), int(last or first)
            if lo > hi or hi - lo + 1 > len(allowed) or part.endswith("-"):
                raise ValueError(f"invalid CPU range: {part}")
            selected.update(range(lo, hi + 1))
        if not selected <= allowed:
            raise ValueError(f"CPUs outside current affinity: {sorted(selected - allowed)}")
        allowed = selected
    capacities = {cpu: _capacity(cpu) for cpu in allowed}
    if not all(capacities.values()):
        return sorted(allowed)
    ranked = sorted(allowed, key=lambda cpu: (-capacities[cpu], cpu))
    if spec == "auto" and len(allowed) == os.cpu_count():
        # Ignore small frequency differences within a class. On three-tier
        # systems leave up to two CPUs from the slowest tier for the host.
        gaps = [
            i
            for i in range(1, len(ranked))
            if capacities[ranked[i]] < 0.92 * capacities[ranked[i - 1]]
        ]
        if len(gaps) >= 2:
            del ranked[max(gaps[-1], len(ranked) - 2) :]
    return ranked


@contextmanager
def inherit_mask(cpus: list[int]):
    """Children inherit the launching thread's mask before they can start workers."""
    if not hasattr(os, "sched_setaffinity"):
        yield
        return
    original = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, cpus)
        yield
    finally:
        os.sched_setaffinity(0, original)


def resize_session(leader: int, cpus: list[int]):
    """Update existing threads in a job's private Linux session, including shell children."""
    if not hasattr(os, "sched_setaffinity"):
        return
    # Change the leader first so subsequent children inherit the new allocation.
    try:
        if os.getsid(leader) != leader:
            return
        os.sched_setaffinity(leader, cpus)
    except ProcessLookupError:
        return
    for path in Path("/proc").iterdir():
        if not path.name.isdecimal():
            continue
        try:
            if os.getsid(int(path.name)) != leader:
                continue
            for thread in (path / "task").iterdir():
                tid = int(thread.name)
                try:
                    if os.getsid(tid) == leader:
                        os.sched_setaffinity(tid, cpus)
                except ProcessLookupError:
                    continue
        except (FileNotFoundError, ProcessLookupError):
            continue
