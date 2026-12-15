import itertools
import math

import pytest

from gpu_cluster_sim import Device, Simulation
from gpu_cluster_sim.timing import HardwareTiming


def exercise(width, batch, ratio, seed=0, *, jitter=False):
    sim = Simulation()
    group = [Device(sim, str(i)) for i in range(width)]
    hardware = HardwareTiming(
        sim, samples_per_second=100, inference_ratio=ratio, seed=seed, jitter=jitter
    )
    sim.run(hardware.infer(group, batch))
    infer_s = sim.now
    sim.run(hardware.train(group, batch))
    return infer_s, sim.now - infer_s


@pytest.mark.parametrize("width", [1, 2, 4, 6, 8])
@pytest.mark.parametrize("batch", [16, 48])
@pytest.mark.parametrize("ratio", [0.80, 0.96])
def test_group_scaling(width, batch, ratio):
    inference, training = exercise(width, batch, ratio)
    assert inference == pytest.approx(batch / (100 * ratio * width))
    assert training == pytest.approx(batch / (100 * width * (1 - 0.015 * (width - 1))))


def test_monotonic_training_over_supported_widths():
    times = [exercise(n, 64, 1)[1] for n in range(1, 9)]
    assert all(a > b for a, b in itertools.pairwise(times))


def test_jitter_is_bounded_repeatable_and_independent():
    def samples(seed, with_inference):
        sim = Simulation()
        gpu = Device(sim, "chip")
        model = HardwareTiming(sim, samples_per_second=1, seed=seed)
        values = []
        for _ in range(4100):
            if with_inference:
                start = sim.now
                sim.run(model.infer([gpu], 1))
                assert 0.97 - 1e-10 <= sim.now - start <= 1.03 + 1e-10
            start = sim.now
            sim.run(model.train([gpu], 1))
            values.append(sim.now - start)
        assert min(values) >= 0.97 - 1e-10 and max(values) <= 1.03 + 1e-10
        assert max(values) - min(values) > 0.04
        return values

    reference = samples(17, False)
    assert reference == samples(17, False)
    assert samples(17, True) == pytest.approx(reference, abs=1e-10)
    assert samples(18, False) != reference


def test_observer_sees_work_and_elapsed_time_only():
    def observe(ratio):
        trace = []
        sim = Simulation(trace=trace.append)
        model = HardwareTiming(sim, samples_per_second=10, inference_ratio=ratio, seed=11)
        assert {name for name in dir(model) if not name.startswith("_")} == {"infer", "train"}
        done = model.infer([Device(sim, "gpu")], 12)
        assert sim.run(done) is None
        for row in trace:
            assert set(row) <= {
                "kind",
                "time_s",
                "op",
                "samples",
                "job_id",
                "devices",
                "queue_s",
                "duration_s",
            }
        return trace

    a, b = observe(0.5), observe(1)
    assert a[:-1] == b[:-1]
    assert a[-1]["duration_s"] == pytest.approx(2 * b[-1]["duration_s"])


@pytest.mark.parametrize("value", [0, -1, math.inf, math.nan])
def test_bad_rates(value):
    with pytest.raises(ValueError):
        HardwareTiming(Simulation(), samples_per_second=value)
    with pytest.raises(ValueError):
        HardwareTiming(Simulation(), samples_per_second=1, inference_ratio=value)


def test_invalid_efficiency_fails_before_compute():
    sim = Simulation()
    model = HardwareTiming(sim, samples_per_second=1, alpha=0.5)
    with pytest.raises(ValueError):
        model.train([Device(sim, str(i)) for i in range(3)], 1)
    assert sim.now == 0
