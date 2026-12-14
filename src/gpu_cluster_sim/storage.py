"""Tiered storage with opaque buffers and event-driven transfers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import simpy

from .core import Link, Simulation, _seconds


@dataclass(frozen=True)
class StoragePointer:
    """A serialisable reference returned by put/get operations."""

    key: str
    size_bytes: int
    tier: str
    generation: int
    uri: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class _Object:
    key: str
    size_bytes: int
    tier: str
    generation: int
    metadata: dict[str, Any]
    lease_until: float = 0.0
    readers: int = 0
    released: simpy.Event | None = None


class TieredStore:
    """A Mooncake-style, tiered object store backed by a discrete-event model.

    ``put``, ``get``, and ``remove`` return SimPy events.  The store keeps
    object metadata only, so a 1 TB experiment consumes no 1 TB host memory.
    DRAM eviction to SSD and SSD restoration to DRAM use the supplied
    :class:`~gpu_cluster_sim.core.Link` objects and therefore contend with
    other transfers on those links.
    """

    def __init__(
        self,
        sim: Simulation,
        *,
        dram_capacity_bytes: int,
        ssd_capacity_bytes: int = 0,
        dram_link: Link | None = None,
        ssd_link: Link | None = None,
        dram_concurrency: int = 32,
        ssd_concurrency: int = 8,
        spill: bool = True,
        restore_to_dram: bool = True,
        lease_grace_s: float = 0.0,
    ) -> None:
        if dram_capacity_bytes < 0 or ssd_capacity_bytes < 0:
            raise ValueError("tier capacities must be non-negative")
        self.sim = sim
        self.env = sim.env
        self._capacity = {"dram": int(dram_capacity_bytes), "ssd": int(ssd_capacity_bytes)}
        self._used = {"dram": 0, "ssd": 0}
        self._objects: dict[str, _Object] = {}
        self._generation: dict[str, int] = {}
        self._key_locks: dict[str, simpy.Resource] = {}
        self._admission = simpy.Resource(self.env, capacity=1)
        self._writing: set[str] = set()
        self._published = self.env.event()
        self._links = {"dram": dram_link, "ssd": ssd_link}
        if any(link is not None and link.sim is not sim for link in self._links.values()):
            raise ValueError("storage links must belong to the same simulation")
        self._queues = {
            "dram": simpy.Resource(self.env, capacity=dram_concurrency),
            "ssd": simpy.Resource(self.env, capacity=ssd_concurrency),
        }
        self.spill = spill
        self.restore_to_dram = restore_to_dram
        self.lease_grace_s = _seconds(lease_grace_s)

    @property
    def objects(self) -> Mapping[str, StoragePointer]:
        return {k: self._pointer(v) for k, v in self._objects.items()}

    @property
    def used_bytes(self) -> Mapping[str, int]:
        return dict(self._used)

    @property
    def free_bytes(self) -> Mapping[str, int]:
        return {t: self._capacity[t] - self._used[t] for t in self._capacity}

    def put(
        self,
        key: str,
        size_bytes: int,
        *,
        metadata: Mapping[str, Any] | None = None,
        tier: str = "dram",
        lease_s: float = 0.0,
    ) -> simpy.events.Process:
        return self.env.process(
            self._locked(
                self._put, str(key), int(size_bytes), dict(metadata or {}), tier, _seconds(lease_s)
            )
        )

    def get(self, key: str, *, restore: bool | None = None) -> simpy.events.Process:
        return self.env.process(
            self._locked(self._get, str(key), self.restore_to_dram if restore is None else restore)
        )

    def remove(self, key: str, *, force: bool = False, wait: bool = False) -> simpy.events.Process:
        return self.env.process(self._locked(self._remove, str(key), force, wait))

    def acquire(self, key: str, *, lease_s: float = 0.0) -> simpy.events.Process:
        return self.env.process(self._locked(self._acquire, str(key), _seconds(lease_s)))

    def release(self, key: str) -> simpy.events.Process:
        return self.env.process(self._release(str(key)))

    def batch_put(self, items: Iterable[tuple[str, int]], **kwargs: Any) -> simpy.events.Process:
        return self.env.process(self._batch_put(list(items), kwargs))

    def batch_get(self, keys: Iterable[str], **kwargs: Any) -> simpy.events.Process:
        return self.env.process(self._batch_get(list(keys), kwargs))

    def batch_remove(self, keys: Iterable[str], **kwargs: Any) -> simpy.events.Process:
        return self.env.process(self._batch_remove(list(keys), kwargs))

    def put_from(self, key: str, ptr: Any, size_bytes: int, **kwargs: Any) -> simpy.events.Process:
        return self.env.process(self._put_from(key, size_bytes, kwargs))

    def get_into(self, key: str, ptr: Any, size_bytes: int) -> simpy.events.Process:
        return self.env.process(self._get_into(key, size_bytes))

    def batch_put_from(
        self, keys: Iterable[str], ptrs: Iterable[Any], sizes: Iterable[int], **kwargs: Any
    ) -> simpy.events.Process:
        return self.env.process(self._batch_put_from(list(keys), list(ptrs), list(sizes), kwargs))

    def batch_get_into(
        self, keys: Iterable[str], ptrs: Iterable[Any], sizes: Iterable[int]
    ) -> simpy.events.Process:
        return self.env.process(self._batch_get_into(list(keys), list(ptrs), list(sizes)))

    def _pointer(self, obj: _Object) -> StoragePointer:
        return StoragePointer(
            obj.key,
            obj.size_bytes,
            obj.tier,
            obj.generation,
            f"mooncake://sim/{obj.key}#{obj.generation}",
            dict(obj.metadata),
        )

    def _lock(self, key):
        if key not in self._key_locks:
            self._key_locks[key] = simpy.Resource(self.env, capacity=1)
        return self._key_locks[key]

    def _locked(self, operation, key, *args):
        with self._lock(key).request() as request:
            yield request
            return (yield from operation(key, *args))

    def _transfer(self, tier, size, operation, key):
        link = self._links[tier]
        if link is not None:
            with self._queues[tier].request() as slot:
                yield slot
                yield link.transfer(size, operation, key=key)

    def _victim(self):
        for obj in self._objects.values():
            if (
                obj.tier == "dram"
                and not obj.readers
                and obj.lease_until + self.lease_grace_s <= self.env.now
                and not self._lock(obj.key).count
                and obj.size_bytes <= self.free_bytes["ssd"]
            ):
                return obj
        return None

    def _spill(self, obj):
        with self._lock(obj.key).request() as lock:
            yield lock
            self._used["ssd"] += obj.size_bytes
            try:
                yield from self._transfer("ssd", obj.size_bytes, "spill", obj.key)
            except BaseException:
                self._used["ssd"] -= obj.size_bytes
                raise
            self._used["dram"] -= obj.size_bytes
            obj.tier = "ssd"
            self.sim.emit("storage_spill", key=obj.key, size_bytes=obj.size_bytes)

    def _reserve(self, tier, size, key):
        if tier not in self._capacity or size < 0:
            raise ValueError("invalid storage tier or size")
        with self._admission.request() as admission:
            yield admission
            while size > self.free_bytes[tier]:
                if tier == "dram" and self.spill and size <= self._capacity[tier]:
                    victim = self._victim()
                    if victim is not None:
                        yield from self._spill(victim)
                        continue
                    if self._writing:
                        yield self._published
                        continue
                raise RuntimeError(f"insufficient {tier} capacity for {key} ({size} bytes)")
            self._used[tier] += size
            if tier == "dram":
                self._writing.add(key)

    def _publish(self, key):
        if key in self._writing:
            self._writing.remove(key)
            self._published.succeed()
            self._published = self.env.event()

    def _put(self, key, size, metadata, tier, lease_s):
        old = self._objects.get(key)
        if old and (old.readers or old.lease_until + self.lease_grace_s > self.env.now):
            raise RuntimeError(f"cannot overwrite leased key {key}")
        credit = old.size_bytes if old and old.tier == tier else 0
        extra = max(0, size - credit)
        yield from self._reserve(tier, extra, key)
        try:
            yield from self._transfer(tier, size, "put", key)
        except BaseException:
            self._used[tier] -= extra
            raise
        finally:
            self._publish(key)
        if old:
            self._used[old.tier] -= old.size_bytes - min(size, credit)
            del self._objects[key]
        generation = self._generation.get(key, 0) + 1
        self._generation[key] = generation
        obj = _Object(key, size, tier, generation, metadata, self.env.now + lease_s)
        self._objects[key] = obj
        self.sim.emit("storage_put", key=key, tier=tier, size_bytes=size, generation=generation)
        return self._pointer(obj)

    def _get(self, key, restore):
        obj = self._objects[key]
        if obj.tier == "ssd" and restore:
            yield from self._reserve("dram", obj.size_bytes, key)
            try:
                yield from self._transfer("ssd", obj.size_bytes, "restore", key)
            except BaseException:
                self._used["dram"] -= obj.size_bytes
                raise
            finally:
                self._publish(key)
            self._used["ssd"] -= obj.size_bytes
            obj.tier = "dram"
            self.sim.emit("storage_restore", key=key, size_bytes=obj.size_bytes)
        else:
            yield from self._transfer(obj.tier, obj.size_bytes, "get", key)
        self._objects[key] = self._objects.pop(key)
        return self._pointer(obj)

    def _remove(self, key, force, wait):
        obj = self._objects.get(key)
        if obj is None:
            return False
        deadline = obj.lease_until + self.lease_grace_s
        if not force and (obj.readers or deadline > self.env.now):
            self.sim.emit("storage_remove_deferred", key=key)
            if not wait:
                return False
            if obj.readers:
                yield obj.released
            if deadline > self.env.now:
                yield self.env.timeout(deadline - self.env.now)
        self._used[obj.tier] -= obj.size_bytes
        del self._objects[key]
        self.sim.emit("storage_remove", key=key, tier=obj.tier, size_bytes=obj.size_bytes)
        return True

    def _acquire(self, key, lease_s):
        obj = self._objects[key]
        if not obj.readers:
            obj.released = self.env.event()
        obj.readers += 1
        obj.lease_until = max(obj.lease_until, self.env.now + lease_s)
        yield self.env.timeout(0)
        return self._pointer(obj)

    def _release(self, key):
        yield self.env.timeout(0)
        obj = self._objects.get(key)
        if obj is None or not obj.readers:
            return False
        obj.readers -= 1
        if not obj.readers:
            obj.released.succeed()
        return True

    def _batch_put(self, items, kwargs):
        events = [self.put(k, n, **kwargs) for k, n in items]
        return list((yield simpy.AllOf(self.env, events)).values())

    def _batch_get(self, keys, kwargs):
        events = [self.get(k, **kwargs) for k in keys]
        return [r for r in (yield simpy.AllOf(self.env, events)).values()]

    def _batch_remove(self, keys, kwargs):
        events = [self.remove(k, **kwargs) for k in keys]
        return [r for r in (yield simpy.AllOf(self.env, events)).values()]

    def _put_from(self, key, size, kwargs):
        yield self.put(key, size, **kwargs)
        return 0

    def _get_into(self, key, size):
        pointer = yield self.get(key)
        if pointer.size_bytes > size:
            raise ValueError(f"size mismatch for {key}: expected {pointer.size_bytes}, got {size}")
        return pointer.size_bytes

    def _batch_put_from(self, keys, ptrs, sizes, kwargs):
        if not (len(keys) == len(ptrs) == len(sizes)):
            raise ValueError("keys, ptrs, and sizes must have equal lengths")
        events = [self.put_from(k, p, n, **kwargs) for k, p, n in zip(keys, ptrs, sizes)]
        return list((yield simpy.AllOf(self.env, events)).values())

    def _batch_get_into(self, keys, ptrs, sizes):
        if not (len(keys) == len(ptrs) == len(sizes)):
            raise ValueError("keys, ptrs, and sizes must have equal lengths")
        events = [self.get_into(k, p, n) for k, p, n in zip(keys, ptrs, sizes)]
        return list((yield simpy.AllOf(self.env, events)).values())


MooncakeStore = TieredStore
