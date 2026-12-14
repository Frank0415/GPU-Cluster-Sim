import random

import pytest

pytest.importorskip("numpy")
from gpu_cluster_sim.lookahead import ReplayIndex, Supply


def test_incremental_updates_match_full_scans():
    rng = random.Random(5)
    keys = list("abcdefghi")
    n = len(keys)
    plan = [key for _ in range(4) for key in rng.sample(keys, n)]
    index = ReplayIndex(plan, n)
    ram, disk, sizes = set(), set(), {}
    for _ in range(150):
        key = rng.choice(keys)
        for tier in (ram, disk):
            (tier.add if rng.randrange(2) else tier.discard)(key)
        sizes[key] = rng.randint(1, 100)
        index.update(key, ram=key in ram, disk=key in disk, size_bytes=sizes[key])
        cursor = rng.randrange(len(plan))
        epoch = cursor // n
        end = (epoch + 1) * n
        published = rng.randint(cursor, end + 2)
        pending = set(rng.sample(keys, 2))
        loading = set(rng.sample(keys, 2))
        missing = ssd = ready = 0
        for i in range(epoch * n, end):
            k = plan[i]
            if k in ram:
                ready += 1
            elif i < published:
                if k in pending and k not in disk | loading:
                    missing += 1
                else:
                    ready += 1
            elif k in disk | loading:
                ssd += 1
            else:
                missing += 1
        assert index.supply(epoch, published, pending=pending, loading=loading) == Supply(
            missing, ssd, ready
        )
        width = rng.randint(1, n + 1)
        cutoff = rng.choice([None, end + 4])
        expected = []
        misses = incoming = freed = 0
        for i in range(cursor, end):
            k = plan[i]
            if i >= published and k not in ram | disk | pending:
                misses += 1
                incoming += sizes.get(k, 10)
            if k in ram and (
                end == len(plan) or (cutoff is not None and plan.index(k, end) >= cutoff)
            ):
                freed += sizes[k]
            count = i - cursor + 1
            if count % width == 0 or i + 1 == end:
                expected.append((count, misses, incoming, freed))
        assert (
            index.windows(
                cursor, published, width, keep_before=cutoff, pending=pending, fallback_bytes=10
            )
            == expected
        )


def test_invalid_epochs_and_last_window():
    for keys in ([], ["a"], ["a", "a"], ["a", "b", "a", "c"]):
        with pytest.raises(ValueError):
            ReplayIndex(keys, 2)
    index = ReplayIndex(["a", "b"], 2)
    index.update("a", ram=True, size_bytes=1 << 40)
    assert index.windows(0, 0, 3) == [(2, 1, 0, 1 << 40)]
    assert index.windows(2, 2, 1) == []
