"""Incremental tier membership for workloads that replay permutations of the same keys."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Supply:
    missing: int
    on_disk: int
    ready: int


class ReplayIndex:
    """A single-owner index. Update it when a key changes size or tier.

    Positions are absolute and zero-based. An epoch contains every key once.
    A key can have a copy on both tiers; RAM wins for supply accounting.
    """

    def __init__(self, keys: Sequence[str], epoch_size: int):
        if epoch_size <= 0 or not keys or len(keys) % epoch_size:
            raise ValueError("expected complete nonempty epochs")
        self.epoch_size = epoch_size
        self._positions = []
        self._next = np.full(len(keys), -1, dtype=np.int64)
        for start in range(0, len(keys), epoch_size):
            positions = {keys[i]: i for i in range(start, start + epoch_size)}
            if len(positions) != epoch_size or (
                start and positions.keys() != self._positions[0].keys()
            ):
                raise ValueError("each epoch must be a permutation of the same keys")
            if start:
                for key, pos in self._positions[-1].items():
                    self._next[pos] = positions[key]
            self._positions.append(positions)
        self._ram = np.zeros(len(keys), dtype=bool)
        self._disk = np.zeros(len(keys), dtype=bool)
        self._sizes = np.zeros(len(keys), dtype=np.int64)

    def update(
        self,
        key: str,
        *,
        ram: bool | None = None,
        disk: bool | None = None,
        size_bytes: int | None = None,
    ) -> None:
        """Change only the supplied fields. Keep the size estimate after eviction."""
        if size_bytes is not None and size_bytes < 0:
            raise ValueError("size must be nonnegative")
        for positions in self._positions:
            i = positions[key]
            if ram is not None:
                self._ram[i] = ram
            if disk is not None:
                self._disk[i] = disk
            if size_bytes is not None:
                self._sizes[i] = size_bytes

    def supply(
        self,
        epoch: int,
        published: int,
        *,
        pending: Iterable[str] = (),
        loading: Iterable[str] = (),
    ) -> Supply:
        """Count published or resident keys, disk-only copies and unresolved misses."""
        if not 0 <= epoch < len(self._positions):
            raise IndexError(epoch)
        positions = self._positions[epoch]
        start = epoch * self.epoch_size
        end = start + self.epoch_size
        pos = min(end, max(start, published))
        ram = self._ram[pos:end]
        disk = self._disk[pos:end]
        in_read = set(loading)
        on_disk = int(np.count_nonzero(disk & ~ram))
        for key in in_read:
            i = positions[key]
            if i >= pos and not self._ram[i] and not self._disk[i]:
                on_disk += 1
        ready = pos - start + int(np.count_nonzero(ram))
        for key in set(pending) - in_read:
            i = positions[key]
            if i < pos and not self._ram[i] and not self._disk[i]:
                ready -= 1
        return Supply(self.epoch_size - ready - on_disk, on_disk, ready)

    def windows(
        self,
        cursor: int,
        published: int,
        width: int,
        *,
        keep_before: int | None = None,
        fallback_bytes: int = 0,
        pending: Iterable[str] = (),
    ) -> list[tuple[int, int, int, int]]:
        """Cumulative visits, misses, incoming bytes and reclaimable bytes per window.

        Retain resident keys whose next use precedes keep_before. With no cutoff,
        only last uses release space. Pending captures need no additional input.
        """
        if not 0 <= cursor <= len(self._ram) or width < 1 or fallback_bytes < 0:
            raise ValueError("invalid cursor, width or byte estimate")
        if cursor == len(self._ram):
            return []
        epoch = cursor // self.epoch_size
        end = (epoch + 1) * self.epoch_size
        span = slice(cursor, end)
        ram = self._ram[span]
        missing = ~(ram | self._disk[span])
        missing[: max(0, published - cursor)] = False
        for key in pending:
            i = self._positions[epoch][key]
            if i >= cursor:
                missing[i - cursor] = False
        sizes = self._sizes[span]
        reuse = self._next[span]
        release = reuse == -1
        if keep_before is not None:
            release |= reuse >= keep_before
        incoming = np.where(missing, np.where(sizes, sizes, fallback_bytes), 0)
        freed = np.where(release & ram, sizes, 0)
        starts = np.arange(0, end - cursor, width)

        def totals(values):
            return np.add.reduceat(values, starts, dtype=np.int64).cumsum().tolist()

        counts = np.minimum(starts + width, end - cursor).tolist()
        return list(zip(counts, totals(missing), totals(incoming), totals(freed)))
