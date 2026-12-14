import pytest

from gpu_cluster_sim.core import Device, Link, Simulation
from gpu_cluster_sim.training import (
    FSDPConfig,
    LayerSpec,
    TrainingConfig,
    TrainingJob,
    layers_from_torch,
)


def test_layers_from_torch_keeps_frozen_weights():
    class Parameter:
        def __init__(self, shape, requires_grad=True):
            self.shape = shape
            self.requires_grad = requires_grad

    class Module:
        def named_parameters(self):
            return [("weight", Parameter((2, 3))), ("frozen", Parameter((4,), False))]

    assert layers_from_torch(Module()) == [
        LayerSpec("weight", 6, 12.0),
        LayerSpec("frozen", 4, 8.0, False),
    ]


def test_plain_single_device_runs_one_step():
    trace = []
    sim = Simulation(trace=trace.append)
    job = TrainingJob(
        sim,
        [LayerSpec("x", 10, 1e12)],
        config=TrainingConfig(
            fsdp=FSDPConfig(enabled=False),
            compute_tflops=1.0,
        ),
    )
    sim.run(job.run(token_count=3))
    assert [event["op"] for event in trace if event["kind"] == "compute.end"] == [
        "forward",
        "backward",
        "optimizer",
    ]
    assert sim.now == 9


def test_fsdp_uses_aggregate_traffic_and_keeps_uneven_tokens():
    trace = []
    calls = []
    sim = Simulation(trace=trace.append)
    link = Link(sim, "collective", 1e12)

    def duration_model(**kwargs):
        if kwargs["operation"] in {"forward", "backward"}:
            calls.append(
                (kwargs["operation"], kwargs["layer"].name, kwargs["tokens"], kwargs["rank"])
            )
        return 0

    devices = [Device(sim, f"r{i}") for i in range(3)]
    job = TrainingJob(
        sim,
        [LayerSpec("x", 10, 0)],
        config=TrainingConfig(
            duration_model=duration_model,
            fsdp=FSDPConfig(world_size=3),
        ),
        devices=devices,
        collective_link=link,
    )
    sim.run(job.run(token_count=5))
    assert sorted(item[2] for item in calls) == [1, 1, 2, 2, 2, 2]
    transfers = [event for event in trace if event["kind"] == "transfer.end"]
    assert len(transfers) == 3
    assert {event["nbytes"] for event in transfers} == {40}


def test_repeated_runs_have_distinct_step_ids():
    trace = []
    sim = Simulation(trace=trace.append)
    job = TrainingJob(
        sim,
        [LayerSpec("x", 1, 0)],
        config=TrainingConfig(
            fsdp=FSDPConfig(enabled=False),
        ),
    )
    sim.run(job.run(token_count=1))
    sim.run(job.run(token_count=1))
    assert [event["step"] for event in trace if event["kind"] == "train_step_start"] == [0, 1]


def test_invalid_token_count_and_devices():
    with pytest.raises(ValueError):
        TrainingJob(
            Simulation(),
            [LayerSpec("x", 1)],
            config=TrainingConfig(
                fsdp=FSDPConfig(world_size=2),
            ),
            devices=[],
        )
    job = TrainingJob(
        Simulation(),
        [LayerSpec("x", 1)],
        config=TrainingConfig(
            fsdp=FSDPConfig(enabled=False),
        ),
    )
    with pytest.raises(ValueError):
        job.run(token_count=0)


def test_slowest_rank_holds_back_next_collective_and_optimizer():
    events = []
    sim = Simulation(trace=events.append)

    def duration(operation, rank, **kwargs):
        if operation == "optimizer":
            return 1
        return 2 if rank else 0.5

    link = Link(sim, "fabric", 10)
    config = TrainingConfig(duration_model=duration, fsdp=FSDPConfig(2), microbatches=2)
    job = TrainingJob(sim, [LayerSpec("a", 5)], config=config, collective_link=link)
    sim.run(job.run(token_count=9))
    assert sim.now == 15
    assert link.bytes_transferred == 60
    assert [
        r["tokens"] for r in events if r["kind"] == "compute.start" and r["op"] == "forward"
    ] == [3, 2, 2, 2]


def test_frozen_layer_without_reshard_only_gathers_once():
    sim = Simulation()
    link = Link(sim, "fabric", 10)
    cfg = TrainingConfig(fsdp=FSDPConfig(2, reshard_after_forward=False))
    job = TrainingJob(sim, [LayerSpec("x", 10, trainable=False)], config=cfg, collective_link=link)
    sim.run(job.run(token_count=4))
    assert link.bytes_transferred == 20


def test_real_torch_module_metadata():
    torch = pytest.importorskip("torch")
    module = torch.nn.Linear(3, 4, device="meta")
    module.bias.requires_grad_(False)
    sim = Simulation()
    link = Link(sim, "fabric", 10)
    job = TrainingJob.from_torch(
        sim, module, config=TrainingConfig(fsdp=FSDPConfig(2)), collective_link=link
    )
    sim.run(job.run(token_count=4))
    assert link.bytes_transferred == 88
