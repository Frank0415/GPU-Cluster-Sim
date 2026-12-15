"""Streaming event log, time-weighted activity signals and incident detection."""

from __future__ import annotations

import gzip
import json
import math
from array import array
from bisect import bisect_right
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from statistics import median

from .core import _active_report

_ROLES = {
    "train": "train",
    "forward": "train",
    "backward": "train",
    "optimizer": "train",
    "prefill": "serve",
    "decode": "serve",
    "switch": "switch",
    "warm": "warm",
}


class Signal:
    """Integrate a piecewise constant signal exactly, including simultaneous updates."""

    def __init__(self):
        self.times = array("d", [0])
        self.values = array("d", [0])
        self.area = array("d", [0])

    def set(self, time, value):
        if time == self.times[-1]:
            self.values[-1] = value
        elif value != self.values[-1]:
            self.area.append(self.area[-1] + (time - self.times[-1]) * self.values[-1])
            self.times.append(time)
            self.values.append(value)

    def integral(self, time):
        i = bisect_right(self.times, time) - 1
        return self.area[i] + (time - self.times[i]) * self.values[i]

    def bins(self, start, end, count):
        width = (end - start) / count
        previous = self.integral(start)
        result = []
        for i in range(1, count + 1):
            current = self.integral(start + i * width)
            result.append(max(0.0, min(1.0, (current - previous) / width)))
            previous = current
        return result


def shifts(values, threshold):
    """Compare persistent regimes. Leave one bin for a transition or spike."""
    next_allowed = 3
    for i in range(3, len(values) - 3):
        if i < next_allowed:
            continue
        left, right = values[i - 3 : i], values[i + 1 : i + 4]
        before, after = median(left), median(right)
        if abs(after - before) < threshold:
            continue
        # Reject isolated spikes and changes dominated by noisy windows.
        separation = max(min(right) - max(left), min(left) - max(right))
        if separation < threshold / 2:
            continue
        yield i, before, after
        next_allowed = i + 4


class Report:
    """Collect one simulation per context. No event scheduling or clock changes."""

    def __init__(self, directory, *, window_s=None, context_s=None, change=0.25):
        for width in (window_s, context_s):
            if width is not None and not (0 < width < math.inf):
                raise ValueError("windows must be positive and finite")
        if not 0 < change <= 1:
            raise ValueError("change must be in (0, 1]")
        self.directory = Path(directory)
        self.window_s = window_s
        self.context_s = context_s
        self.change = change
        self.sim = None
        self.core = []
        self.devices = {}
        self.activity = {}
        self.links = {}
        self.levels = {}
        self._flows = Counter()
        self._pressure = {}
        self._stores = 0
        self._switches = {}
        self.count = 0
        self._encode = json.JSONEncoder(separators=(",", ":"), ensure_ascii=False).encode
        self._files = ExitStack()

    def __enter__(self):
        self._token = _active_report.set(self)
        return self

    def attach(self, sim):
        if self.sim is not None:
            raise ValueError("each report needs its own simulation")
        self.directory.mkdir(parents=True, exist_ok=False)
        self._stream = self._files.enter_context(
            gzip.open(self.directory / "full.jsonl.gz", "xt", encoding="utf-8", compresslevel=1)  # noqa: SIM115 - owned by the report ExitStack
        )
        self.sim = sim

    def device(self, name):
        self.devices[name] = Signal()

    def store(self):
        self._stores += 1
        return f"Store {self._stores}"

    def marker(self, kind, label, **data):
        self.record(dict(kind="marker", event=kind, label=label, time_s=self.sim.now, **data))

    def level(self, name, used, capacity):
        if capacity:
            self.record(
                {
                    "kind": "cache_level",
                    "time_s": self.sim.now,
                    "name": name,
                    "used": used,
                    "capacity": capacity,
                }
            )

    def record(self, row):
        self._stream.write(self._encode(row) + "\n")
        self.count += 1
        t = row["time_s"]
        kind = row["kind"]
        if kind in ("compute.start", "compute.end"):
            start = kind == "compute.start"
            op = row["op"]
            role = _ROLES.get(op, "other")
            for device in row["devices"]:
                self.devices[device].set(t, int(start))
                pair = (device, role)
                if pair not in self.activity:
                    self.activity[pair] = Signal()
                self.activity[pair].set(t, int(start))
            if op == "switch":
                if start:
                    self._switches[row["job_id"]] = t
                else:
                    begin = self._switches.pop(row["job_id"])
                    self.core.append(
                        {
                            "time_s": begin,
                            "end_s": t,
                            "kind": "switch",
                            "label": row.get("edge", "Switch"),
                            "duration_s": t - begin,
                        }
                    )
        elif kind in ("transfer.start", "transfer.end"):
            name = row["link"]
            if name not in self.links:
                self.links[name] = Signal()
            self._flows[name] += 1 if kind == "transfer.start" else -1
            self.links[name].set(t, int(self._flows[name] > 0))
        elif kind == "cache_level":
            name = row["name"]
            if name not in self.levels:
                self.levels[name] = Signal()
            ratio = row["used"] / row["capacity"]
            self.levels[name].set(t, ratio)
            state = self._pressure.get(name, 0)
            if ratio < 0.90:
                self._pressure[name] = 0
            elif ratio >= 0.98:
                new = 2 if ratio >= 1 else 1
                if new > state:
                    self._pressure[name] = new
                    self.core.append(
                        {
                            "time_s": t,
                            "kind": "cache_full" if new == 2 else "cache_high",
                            "label": name,
                            "used": row["used"],
                            "capacity": row["capacity"],
                            "ratio": ratio,
                        }
                    )
        elif kind == "marker":
            self.core.append({**row, "kind": row["event"]})

    def finish(self):
        from .fingerprint import render

        end = self.sim.now
        if end > 0:
            width = self.window_s or end / 120
            count = math.floor(end / width + 1e-9)
            if count > 1_000_000:
                raise ValueError("more than a million detection windows; increase window_s")
            if count >= 7:
                groups = {}
                for role in ("serve", "train"):
                    signals = [x for (_, r), x in self.activity.items() if r == role]
                    if signals:
                        bins = [x.bins(0, count * width, count) for x in signals]
                        groups[role] = [sum(x) / len(self.devices) for x in zip(*bins)]
                if self.devices:
                    groups["GPU pool"] = [
                        sum(x) / len(self.devices)
                        for x in zip(
                            *(s.bins(0, count * width, count) for s in self.devices.values())
                        )
                    ]
                for name, sig in self.links.items():
                    groups["link " + name] = sig.bins(0, count * width, count)
                for name, values in groups.items():
                    for i, before, after in shifts(values, self.change):
                        self.core.append(
                            {
                                "kind": "utilization",
                                "label": name,
                                # Interpolate the mixed transition bin between the stable levels.
                                "time_s": (
                                    i + min(1.0, max(0.0, (values[i] - after) / (before - after)))
                                )
                                * width,
                                "estimated": True,
                                "before": before,
                                "after": after,
                                "window_s": width,
                            }
                        )
        self.core.sort(key=lambda x: x["time_s"])
        settings = {
            "duration_s": end,
            "entries": self.count,
            "core_events": len(self.core),
            "window_s": self.window_s or end / 120,
            "context_s": self.context_s or end / 30,
            "change": self.change,
            "devices": list(self.devices),
            "links": list(self.links),
        }
        (self.directory / "report.json").write_text(
            json.dumps(settings, indent=2), encoding="utf-8"
        )
        with (self.directory / "core.jsonl").open("w", encoding="utf-8") as out:
            for row in self.core:
                print(json.dumps(row, ensure_ascii=False), file=out)
        render(self, end)

    def __exit__(self, exc_type, exc, tb):
        _active_report.reset(self._token)
        if self.sim is None:
            return
        self.sim.report = None
        with self._files:
            if exc is not None:
                self.marker("failure", exc_type.__name__)
        self.finish()
