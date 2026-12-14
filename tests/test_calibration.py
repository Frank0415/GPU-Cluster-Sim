from types import SimpleNamespace

import pytest

from gpu_cluster_sim.calibration import TimingTable


def test_curve(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("op,units,duration_s\nprefill,10,3\nprefill,0,1\nprefill,10,7\n")
    t = TimingTable.from_csv(path)
    assert t.duration("prefill", 5) == 3
    assert t.inference(phase="prefill", batch_tokens=50, batch_size=3) == 5
    with pytest.raises(KeyError):
        t.duration("decode", 1)


def test_per_layer():
    t = TimingTable([("forward", 1, 2), ("forward/embedding", 1, 1)])
    for name, expected in [("embedding", 1), ("mlp", 2)]:
        assert (
            t.training(operation="forward", layer=SimpleNamespace(name=name), tokens=1) == expected
        )
    with pytest.raises(ValueError):
        TimingTable([("forward", 1, float("nan"))])
