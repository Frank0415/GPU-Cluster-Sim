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
        if sim.report is not None:
            self._store_id = sim.report.store()
        self._objects: dict[str, _Object] = {}
        self._generation: dict[str, int] = {}
        self._key_locks: dict[str, simpy.Resource] = {}
        self._spill_done: simpy.Event | None = None
        self._reads: dict[simpy.resources.resource.Request, simpy.Event] = {}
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

    def _account(self, tier, delta):
        self._used[tier] += delta
        if delta and self.sim.report is not None:
            self.sim.report.level(
                f"{self._store_id} {tier.upper()}", self._used[tier], self._capacity[tier]
            )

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
        lock = self._lock(key)
        with lock.request() as request:
            # A granted request owns the key even before its process resumes.
            if self.spill and operation == self._get:
                self._reads[request] = self.env.event()
            try:
                yield request
                return (yield from operation(key, *args))
            finally:
                done = self._reads.pop(request, None)
                if done is not None:
                    done.succeed()
                # No successor can arrive until SimPy resumes another process.
                if key not in self._objects and not lock.queue:
                    del self._key_locks[key]

    def _transfer(self, tier, size, operation, key):
        link = self._links[tier]
        if link is not None:
            with self._queues[tier].request() as slot:
                yield slot
                yield link.transfer(size, operation, key=key)

    def _victim(self):
        pending = []
        for obj in self._objects.values():
            if (
                obj.tier == "dram"
                and not obj.readers
                and obj.lease_until + self.lease_grace_s <= self.env.now
                and obj.size_bytes <= self.free_bytes["ssd"]
            ):
                lock = self._lock(obj.key)
                # A queued operation may already be next in line at release.
                requests = lock.users or lock.queue
                if not requests:
                    return obj, None
                if requests[0] in self._reads:
                    pending.append(self._reads[requests[0]])
        if self._writing:
            pending.append(self._published)
        return None, self.env.any_of(pending) if pending else None

    def _spill(self, obj):
        with self._lock(obj.key).request() as lock:
            self._account("ssd", obj.size_bytes)
            try:
                yield lock
                yield from self._transfer("ssd", obj.size_bytes, "spill", obj.key)
            except BaseException:
                self._account("ssd", -obj.size_bytes)
                raise
            self._account("dram", -obj.size_bytes)
            obj.tier = "ssd"
            self.sim.emit("storage_spill", key=obj.key, size_bytes=obj.size_bytes)

    def _reserve(self, tier, size, key):
        if tier not in self._capacity or size < 0:
            raise ValueError("invalid storage tier or size")
        # SimPy runs the capacity check and reservation atomically until a yield.
        # Only spills serialize. A wait never blocks unrelated admissions.
        while size > self.free_bytes[tier]:
            if tier != "dram" or not self.spill or size > self._capacity[tier]:
                raise RuntimeError(f"insufficient {tier} capacity for {key} ({size} bytes)")
            if self._spill_done is not None:
                yield self._spill_done
                continue
            victim, ready = self._victim()
            if victim is not None:
                self._spill_done = self.env.event()
                try:
                    yield from self._spill(victim)
                finally:
                    self._spill_done.succeed()
                    self._spill_done = None
            elif ready is not None:
                yield ready
            else:
                raise RuntimeError(f"insufficient {tier} capacity for {key} ({size} bytes)")
        self._account(tier, size)
        if self.spill and tier == "dram":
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
            self._account(tier, -extra)
            raise
        finally:
            self._publish(key)
        if old:
            self._account(old.tier, -(old.size_bytes - min(size, credit)))
            del self._objects[key]
        generation = self._generation.get(key, 0) + 1
        self._generation[key] = generation
        obj = _Object(key, size, tier, generation, metadata, self.env.now + lease_s)
        self._objects[key] = obj
        self.sim.emit("storage_put", key=key, tier=tier, size_bytes=size, generation=generation)
        return self._pointer(obj)

    def compact(
        self,
        ref: StoragePointer,
        size_bytes: int,
        link: Link,
        *,
        reuse_read: bool = False,
        headroom_bytes: int = 0,
    ) -> simpy.events.Process:
        """Stage a smaller DRAM copy. Return its pointer or None on a conflict."""
        if link.sim is not self.sim:
            raise ValueError("link belongs to another simulation")
        if not isinstance(size_bytes, int) or not 0 < size_bytes < ref.size_bytes:
            raise ValueError("new size must be positive and smaller than the original")
        if not isinstance(headroom_bytes, int) or headroom_bytes < 0:
            raise ValueError("invalid headroom")
        return self.env.process(self._compact(ref, size_bytes, link, reuse_read, headroom_bytes))

    def _can_replace(self, ref):
        obj = self._objects.get(ref.key)
        lock = self._key_locks.get(ref.key)
        return (
            obj is not None
            and obj.tier == "dram"
            and obj.generation == ref.generation
            and obj.size_bytes == ref.size_bytes
            and not obj.readers
            and obj.lease_until + self.lease_grace_s <= self.env.now
            and not (lock and (lock.count or lock.queue))
        )

    def _compact(self, ref, size, link, reuse_read, headroom):
        if self.free_bytes["dram"] < size + headroom or not self._can_replace(ref):
            return None
        # Never evict demand data for a speculative copy. Both generations
        # count against DRAM until the atomic commit or rollback.
        self._account("dram", size)
        committed = False
        try:
            if not reuse_read:
                try:
                    snapshot = yield self.get(ref.key, restore=False)
                except KeyError:
                    return None
                if snapshot.generation != ref.generation:
                    return None
                yield link.transfer(ref.size_bytes, "compact_read", key=ref.key)
            yield link.transfer(size, "compact_write", key=ref.key)
            yield from self._transfer("dram", size, "compact", ref.key)
            if not self._can_replace(ref):
                return None
            obj = self._objects[ref.key]
            obj.generation += 1
            self._generation[ref.key] = obj.generation
            obj.size_bytes = size
            committed = True
        finally:
            self._account("dram", -ref.size_bytes if committed else -size)
        self.sim.emit(
            "storage_compact",
            key=ref.key,
            generation=obj.generation,
            old_bytes=ref.size_bytes,
            size_bytes=size,
        )
        return self._pointer(obj)

    def _get(self, key, restore):
        obj = self._objects[key]
        if obj.tier == "ssd" and restore:
            yield from self._reserve("dram", obj.size_bytes, key)
            try:
                yield from self._transfer("ssd", obj.size_bytes, "restore", key)
            except BaseException:
                self._account("dram", -obj.size_bytes)
                raise
            finally:
                self._publish(key)
            self._account("ssd", -obj.size_bytes)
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
        if force and obj.readers:
            raise RuntimeError(f"cannot force removal during an active read of {key}")
        deadline = obj.lease_until + self.lease_grace_s
        if not force and (obj.readers or deadline > self.env.now):
            self.sim.emit("storage_remove_deferred", key=key)
            if not wait:
                return False
            if obj.readers:
                yield obj.released
            if deadline > self.env.now:
                yield self.env.timeout(deadline - self.env.now)
        self._account(obj.tier, -obj.size_bytes)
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
