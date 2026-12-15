import pytest

from gpu_cluster_sim import Device, Link, Simulation
from gpu_cluster_sim.pipeline import Pipeline, PrefetchCursor
from gpu_cluster_sim.storage import TieredStore
from gpu_cluster_sim.timing import HardwareTiming


def setup_pipeline(*, shared=False, depth=2, workers=1, handoff=0):
    log = []
    sim = Simulation(trace=log.append)
    store = TieredStore(sim, dram_capacity_bytes=100)
    refs = sim.run(store.batch_put([(str(i), 10) for i in range(10)]))
    gpu = [Device(sim, str(i)) for i in range(2)]
    timing = HardwareTiming(sim, samples_per_second=1, jitter=False)
    links = [Link(sim, str(i), 10) for i in range(2)]
    if shared:
        links[1] = links[0]
    pipe = Pipeline(store, gpu, links, timing, depth=depth, workers=workers, handoff_s=handoff)
    return sim, store, refs, pipe, log


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("depth", [1, 2, 4])
def test_fetch_overlap_and_order(shared, depth):
    sim, store, refs, pipe, log = setup_pipeline(shared=shared, depth=depth)
    first = [refs[:2], refs[2:4]]
    second = [refs[4:6], refs[6:8]]
    one = sim.run(pipe.step(first, preview=second))
    assert one.exposed_s == (4 if shared else 2)
    two = sim.run(pipe.step(second))
    assert two.exposed_s < one.exposed_s
    if not shared and depth >= 2:
        assert two.exposed_s == 0
    ledger = pipe.finish(8)
    assert ledger.issued == ledger.handed == 8
    assert ledger.peak <= 2 * depth
    for i in range(2):
        assert [e["key"] for e in log if e["kind"] == "handoff" and e["rank"] == i] == [
            r.key for r in first[i] + second[i]
        ]
    assert sum(e["nbytes"] for e in log if e["kind"] == "transfer.end") == 80
    assert all(sim.run(store.batch_remove([r.key for r in refs])))
    assert store.used_bytes == {"dram": 0, "ssd": 0}


def test_rank_change_requires_drain_and_counts_only_launched_transfers():
    sim, _, refs, p, _ = setup_pipeline(depth=1)
    sim.run(p.step([[refs[0]], [refs[1]]], preview=[refs[2:6], refs[6:10]]))
    with pytest.raises(RuntimeError, match="unfinished"):
        p.finish(2)
    with pytest.raises(ValueError, match="drain"):
        sim.run(p.step([refs[2:]]))
    sim.run(p.drain())
    sim.run(p.step([refs[2:]]))
    ledger = p.finish(10)
    assert (ledger.issued, ledger.handed, ledger.discarded) == (12, 10, 2)
    with pytest.raises(RuntimeError, match="ledger"):
        p.finish(9)


def test_uneven_lanes_wait_for_the_slowest_and_bound_workers():
    sim, _, refs, p, log = setup_pipeline(depth=4, workers=2, handoff=0.2)
    step = sim.run(p.step([refs[:1], refs[1:5]]))
    assert step.rank_wait_s == pytest.approx([1, 3.6])
    assert step.exposed_s == pytest.approx(4.4)
    assert p.finish(5).peak == 5
    live = [0, 0]
    for e in log:
        if e["kind"].startswith("transfer."):
            i = e["rank"]
            live[i] += 1 if e["kind"] == "transfer.start" else -1
            assert 0 <= live[i] <= 2
    assert live == [0, 0]


def test_stale_and_missing_references_never_train():
    sim, store, refs, p, log = setup_pipeline()
    sim.run(store.put(refs[0].key, 10))
    with pytest.raises(RuntimeError, match="stale"):
        sim.run(p.step([refs[:2]]))
    assert p.finish(0).discarded == 2
    assert sim.run(store.remove(refs[0].key))
    with pytest.raises(KeyError):
        sim.run(p.step([[refs[0]]]))
    assert not any(e["kind"] == "compute.start" for e in log)
    assert p.finish(0).discarded == 3


def test_lease_held_until_fetch_finishes():
    sim, store, refs, p, _ = setup_pipeline()
    step = p.step([[refs[0]]])
    sim.run(until=0.5)
    assert sim.run(store.remove("0")) is False
    with pytest.raises(RuntimeError, match="active read"):
        sim.run(store.remove("0", force=True))
    sim.run(step)
    assert sim.run(store.remove("0"))
    p.finish(1)


def test_turn_caps_rewind_and_admission_denial():
    cursor = PrefetchCursor(max_scan=8, max_submit=4)
    accepted = []

    def submit(i):
        accepted.append(i)
        return True

    assert cursor.advance(0, 128, eligible=lambda i: False, submit=submit) == 0
    assert cursor.position == 8
    assert cursor.advance(0, 128, eligible=lambda i: True, submit=submit) == 4
    cursor.rewind(9)
    assert cursor.advance(10, 128, eligible=lambda i: True, submit=lambda i: False) == 0
    assert cursor.position == 10
    assert cursor.advance(10, 12, eligible=lambda i: i == 11, submit=submit) == 1
    assert accepted == [8, 9, 10, 11, 11]


def test_same_width_preview_reorder_is_rejected_without_losing_work():
    sim, _, refs, p, _ = setup_pipeline()
    preview = [refs[2:4], refs[4:6]]
    sim.run(p.step([[refs[0]], [refs[1]]], preview=preview))
    with pytest.raises(ValueError, match="assignment"):
        sim.run(p.step(preview[::-1]))
    sim.run(p.step(preview))
    assert p.finish(6).discarded == 0


def test_prefetch_turn_does_not_refill_unboundedly():
    cursor = PrefetchCursor(max_scan=128, max_submit=4)
    seen = []
    while cursor.position < 128:
        assert (
            cursor.advance(0, 128, eligible=lambda i: True, submit=lambda i: seen.append(i) is None)
            == 4
        )
    assert seen == list(range(128))


def test_no_step_when_empty_or_duplicate():
    _, _, refs, p, _ = setup_pipeline()
    with pytest.raises(ValueError):
        p.step([[], refs])
    with pytest.raises(ValueError, match="duplicate"):
        p.step([[refs[0]], [refs[0]]])
    assert p.finish(0).issued == 0
