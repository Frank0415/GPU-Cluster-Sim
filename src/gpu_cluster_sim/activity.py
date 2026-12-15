"""Buffered binary sink for completed compute and fetch intervals."""

from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path


class ActivityTrace:
    """Use as a Simulation trace callback. Device order defines mask bits."""

    def __init__(self, directory: Path | str, devices: Sequence[str]):
        if not 1 <= len(devices) <= 64 or len(set(devices)) != len(devices):
            raise ValueError("expected 1 to 64 unique device names")
        self.directory = Path(directory)
        self._bits = {name: 1 << i for i, name in enumerate(devices)}
        self._ops: dict[str, int] = {}
        self._activity = struct.Struct("<ddBB" if len(devices) <= 8 else "<ddBQ")
        self._fetch = struct.Struct("<ddQ")
        self._files = ExitStack()

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=False)
        with ExitStack() as stack:
            self._compute_file = stack.enter_context(
                (self.directory / "activity.bin").open("xb", buffering=1 << 20)
            )
            self._fetch_file = stack.enter_context(
                (self.directory / "fetch.bin").open("xb", buffering=1 << 20)
            )
            self._files = stack.pop_all()
        return self

    def __call__(self, row: dict):
        kind = row["kind"]
        if kind == "compute.end":
            op = row["op"]
            if op not in self._ops:
                if len(self._ops) == 256:
                    raise ValueError("too many distinct operations for the trace")
                self._ops[op] = len(self._ops)
            mask = 0
            for name in row["devices"]:
                bit = self._bits[name]
                if mask & bit:
                    raise ValueError("duplicate device name in compute interval")
                mask |= bit
            end = row["time_s"]
            self._compute_file.write(
                self._activity.pack(end - row["duration_s"], end, self._ops[op], mask)
            )
        elif kind == "transfer.end" and row["op"] == "fetch":
            end = row["time_s"]
            self._fetch_file.write(self._fetch.pack(end - row["duration_s"], end, row["nbytes"]))

    def __exit__(self, *exc):
        self._files.close()
        for name, values in (("ops", self._ops), ("devices", self._bits)):
            (self.directory / f"{name}.json").write_text(json.dumps(values), encoding="utf-8")
