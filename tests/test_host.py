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
    names = [r["name"] for r in obs.snapshot()]
    assert sorted(names) == ["next", "shared", "update"]
    assert names.index("shared") < names.index("update")


def test_live_snapshot_is_empty_after_failure():
    obs = HostObserver()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(ValueError):
            obs.submit(pool, "bad", int, "invalid").result(timeout=5)
        assert obs.live_snapshot() == []


def test_throughput_uses_the_elapsed_interval_not_summed_spans(monkeypatch):
    stamps = iter([(0, 0), (1, 1), (4, 2), (5, 3), (7, 5), (10, 6)])
    monkeypatch.setattr(host, "_stamp", lambda: next(stamps))
    obs = HostObserver()
    with obs.measure("work", units=2), obs.measure("work", units=3):
        pass
    with pytest.raises(ValueError), obs.measure("work", units=9):
        raise ValueError
    assert obs.method_stats("work") == {
        "calls": 3,
        "failed": 1,
        "units": 5,
        "elapsed_ns": 10,
        "wall_ns": 11,
        "cpu_ns": 5,
        "cpu_fraction": 5 / 11,
        "units_per_s": 5e8,
    }
    with pytest.raises(KeyError):
        obs.method_stats("missing")


def test_export_keeps_clock_domains_separate(tmp_path):
    virtual = []
    sim = Simulation(trace=virtual.append)
    sim.run(sim.env.timeout(30))
    sim.emit("ready")
    obs = HostObserver(stack_threshold_ns=0)
    with obs.measure("update"):
        pass
    output = tmp_path / "combined.jsonl"
    obs.write_jsonl(output, virtual_events=virtual)
    event, call = map(json.loads, output.read_text().splitlines())
    assert event == {"clock": "virtual", "time_s": 30, "kind": "ready"}
    assert "clock" not in virtual[0]
    assert call["clock"] == "host" and "time_s" not in call
    assert any("in test_export_keeps_clock_domains_separate" in loc for loc in call["stack"])
    with pytest.raises(FileExistsError):
        obs.write_jsonl(output)


def test_bounded_records_and_drain_preserve_drop_count():
    obs = HostObserver(max_records=2)
    for name in ["a", "b", "c"]:
        with obs.measure(name):
            pass
    assert [r["name"] for r in obs.snapshot()] == ["b", "c"]
    assert [r["name"] for r in obs.drain()] == ["b", "c"]
    assert obs.snapshot() == [] and obs.dropped == 1
    with obs.measure("d"):
        pass
    assert [r["name"] for r in obs.drain()] == ["d"]
    assert obs.dropped == 1
    with pytest.raises(ValueError):
        HostObserver(max_records=0)


def test_drain_during_concurrent_submission_does_not_lose_or_repeat_calls():
    obs = HostObserver(max_records=None)
    gate = threading.Barrier(5, timeout=5)

    def produce(worker):
        for i in range(20):
            with obs.measure(f"{worker}/{i}"):
                pass
            if i == 9:
                gate.wait()

    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(produce, i) for i in range(4)]
        gate.wait()
        rows = obs.drain()
        for job in jobs:
            job.result(timeout=5)
    rows.extend(obs.drain())
    assert len(rows) == 80 and obs.dropped == 0
    assert {r["name"] for r in rows} == {f"{i}/{j}" for i in range(4) for j in range(20)}
