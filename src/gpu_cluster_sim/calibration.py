"""Fit per-operation service times from measured samples."""

from __future__ import annotations

import csv
import math
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import median


class TimingTable:
    """Piecewise linear curves over (operation, work units, duration in seconds)."""

    def __init__(self, samples: Iterable[tuple[str, int, float]]):
        groups = defaultdict(lambda: defaultdict(list))
        for op, units, seconds in samples:
            if not op or units < 0 or not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"invalid measurement: {(op, units, seconds)}")
            groups[op][units].append(seconds)
        if not groups:
            raise ValueError("no timing samples")
        self._curves = {}
        for op, measurements in groups.items():
            sizes = sorted(measurements)
            self._curves[op] = (sizes, [median(measurements[x]) for x in sizes])

    @classmethod
    def from_csv(cls, path: str | Path) -> TimingTable:
        with open(path, newline="", encoding="utf-8") as source:
            rows = csv.DictReader(source)
            required = {"op", "units", "duration_s"}
            if not required.issubset(rows.fieldnames or ()):
                raise ValueError("expected CSV columns: op, units, duration_s")
            return cls((r["op"], int(r["units"]), float(r["duration_s"])) for r in rows)

    def duration(self, op: str, units: int) -> float:
        """Take medians of repeats and clamp outside the measured range."""
        if units < 0:
            raise ValueError("units must be nonnegative")
        if op not in self._curves:
            raise KeyError(f"no timing curve for {op!r}")
        sizes, times = self._curves[op]
        i = bisect_left(sizes, units)
        if i == 0:
            return times[0]
        if i == len(sizes):
            return times[-1]
        frac = (units - sizes[i - 1]) / (sizes[i] - sizes[i - 1])
        return times[i - 1] + frac * (times[i] - times[i - 1])

    def inference(self, *, phase: str, batch_tokens: int, **_) -> float:
        return self.duration(phase, batch_tokens)

    def training(self, *, operation: str, layer, tokens: int, **_) -> float:
        if layer is not None:
            specific = f"{operation}/{layer.name}"
            if specific in self._curves:
                return self.duration(specific, tokens)
        return self.duration(operation, tokens)
