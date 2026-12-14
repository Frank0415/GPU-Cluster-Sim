import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from gpu_cluster_sim import Simulation, host
from gpu_cluster_sim.host import HostObserver


@pytest.mark.parametrize("factory", [threading.Lock, threading.RLock])
def test_contender_reaches_a_held_native_lock(factory):
    observer = HostObserver()
    native = factory()
    start = threading.Barrier(2, timeout=5)
    missed = threading.Event()

    class Probe:
        def acquire(self, *args):
            acquired = native.acquire(*args)
            if not acquired:
                missed.set()
            return acquired

        def release(self):
            native.release()

    lock = observer.wrap_lock("shared", Probe())

    def contender():
        start.wait()
        with lock:
            return threading.get_ident()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with lock:
            future = pool.submit(contender)
            start.wait()
            assert missed.wait(5)
            assert not future.done()
        other_id = future.result(timeout=5)

    rows = {r["thread_id"]: r for r in observer.snapshot()}
    assert len(rows) == 2
    owner, waiter = rows[threading.get_ident()], rows[other_id]
    assert owner["contended"] is False
    assert waiter["contended"] is True
    assert waiter["start_ns"] <= owner["end_ns"] <= waiter["start_ns"] + waiter["wait_ns"]
    for row in rows.values():
        assert row["kind"] == "host.lock" and row["acquired"]
        assert row["hold_ns"] + row["wait_ns"] == row["end_ns"] - row["start_ns"]
        assert row["wait_cpu_ns"] >= 0 and row["hold_cpu_ns"] >= 0
        assert row["pid"] == os.getpid() and row["thread_name"]


def test_rlock_recursion_and_exception_leave_one_outer_hold():
    observer = HostObserver()
    native = threading.RLock()
    lock = observer.wrap_lock("cache", native)
    failure = ValueError("failure")
    with pytest.raises(ValueError) as caught, lock:
        assert lock.acquire(False)
        with lock:
            pass
        lock.release()
        assert observer.snapshot() == []
        raise failure
    assert caught.value is failure
    (row,) = observer.snapshot()
    assert row["acquired"] and not row["ok"]
    with ThreadPoolExecutor(max_workers=1) as pool:

        def check():
            assert native.acquire(False)
            native.release()

        pool.submit(check).result(timeout=5)


def test_failed_acquire_does_not_create_a_hold():
    observer = HostObserver()
    raw = threading.Lock()
    lock = observer.wrap_lock("busy", raw)
    with raw:
        assert not lock.acquire(False)
        assert not lock.acquire(timeout=0)
        with pytest.raises(ValueError):
            lock.acquire(False, timeout=1)
    first, second = observer.snapshot()
    for row in [first, second]:
        assert not row["acquired"] and row["hold_ns"] == row["hold_cpu_ns"] == 0
    assert lock.acquire(timeout=1)
    lock.release()
    with pytest.raises(RuntimeError):
        lock.release()


def test_nested_observers_defer_stack_and_export_until_release(monkeypatch, tmp_path):
    first = HostObserver(stack_threshold_ns=0)
    second = HostObserver(stack_threshold_ns=0)
    a, b = threading.Lock(), threading.Lock()
    calls = []
    path = tmp_path / "host.jsonl"

    def stack():
        calls.append((a.locked(), b.locked()))
        return ["caller"]

    monkeypatch.setattr(host, "_stack", stack)
    with first.wrap_lock("a", a):
        with second.wrap_lock("b", b), second.measure("update", units=3):
            pass
        assert not calls and not second.snapshot()
        with pytest.raises(RuntimeError):
            second.write_jsonl(path)
        assert not path.exists()
    assert calls == [(False, False)] * 3
    method, lock = second.snapshot()
    assert method["units"] == 3 and method["ok"]
    assert method["cpu_ns"] >= 0 and method["wall_ns"] >= 0
    assert method["stack"] == ["caller"] and lock["name"] == "b"
    second.write_jsonl(path)
    assert [json.loads(line) for line in path.read_text().splitlines()] == second.snapshot()


def test_stack_failure_cannot_replace_application_exception(monkeypatch):
    def unavailable():
        raise RuntimeError("stack unavailable")

    monkeypatch.setattr(host, "_stack", unavailable)
    obs = HostObserver(stack_threshold_ns=0)
    lock = obs.wrap_lock("index", threading.Lock())
    with pytest.raises(KeyError), obs.measure("lookup"), lock:
        raise KeyError("missing")
    held, call = obs.snapshot()
    assert not call["ok"] and call["units"] == 0
    assert held["stack_unavailable"] and call["stack_unavailable"]
    assert lock.acquire(False)
    lock.release()


def test_native_wait_does_not_block_virtual_clock():
    sim = Simulation()
    obs = HostObserver()
    ready, release = threading.Event(), threading.Event()

    def work(*, value):
        ready.set()
        assert release.wait(5)
        return value

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = obs.submit(pool, "work", work, value=17)
        try:
            assert ready.wait(5)
            sim.run(sim.env.timeout(100_000))
            assert not future.done() and not obs.snapshot()
        finally:
            release.set()
        assert future.result(timeout=5) == 17
        with pytest.raises(ZeroDivisionError):
            obs.submit(pool, "error", divmod, 1, 0).result(timeout=5)
    assert sim.now == 100_000
    good, bad = obs.snapshot()
    assert good["thread_id"] != threading.get_ident()
    assert good["clock"] == "host" and "time_s" not in good
    assert good["ok"] and not bad["ok"]


def test_live_snapshot_only_exposes_running_calls_on_this_observer():
    obs, other = HostObserver(), HostObserver()
    arrived = threading.Barrier(3, timeout=5)
    release = threading.Event()
    raw = threading.Lock()
    lock = obs.wrap_lock("shared", raw)

    def stalled(value):
        with lock:
            arrived.wait()
            assert release.wait(5)
            return value

    def unrelated():
        arrived.wait()
        assert release.wait(5)

    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            owner = obs.submit(pool, "update", stalled, "private payload")
            foreign = other.submit(pool, "unrelated", unrelated)
            arrived.wait()
            queued = obs.submit(pool, "next", int, 42)
            assert not obs.snapshot()
            (sample,) = obs.live_snapshot()
            assert sample["name"] == "update" and sample["kind"] == "host.live"
            assert any("in stalled" in loc for loc in sample["stack"])
            assert "private payload" not in json.dumps(sample)
            assert not obs.snapshot()
        finally:
            release.set()
        assert owner.result(timeout=5) == "private payload"
        foreign.result(timeout=5)
        assert queued.result(timeout=5) == 42
    assert not obs.live_snapshot()
    assert [r["name"] for r in obs.snapshot()] == ["shared", "update", "next"]


def test_live_snapshot_is_empty_after_failure():
    obs = HostObserver()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(ValueError):
            obs.submit(pool, "bad", int, "invalid").result(timeout=5)
        assert obs.live_snapshot() == []
