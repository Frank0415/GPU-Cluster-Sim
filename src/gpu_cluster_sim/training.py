"""Trace-calibrated plain PyTorch and fully sharded training workloads."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from math import prod
from typing import Any

import simpy

from .core import Device, Link, Simulation

DurationModel = Callable[..., float]


@dataclass(frozen=True)
class LayerSpec:
    name: str
    parameters: int
    flops_per_token: float | None = None
    trainable: bool = True

    def __post_init__(self):
        if self.parameters < 0 or (self.flops_per_token is not None and self.flops_per_token < 0):
            raise ValueError("parameter counts and FLOPs must be nonnegative")


@dataclass(frozen=True)
class FSDPConfig:
    world_size: int = 1
    enabled: bool = True
    reshard_after_forward: bool = True


@dataclass(frozen=True)
class TrainingConfig:
    duration_model: DurationModel | None = None
    fsdp: FSDPConfig = field(default_factory=FSDPConfig)
    compute_tflops: float = 1.0
    dtype_bytes: int = 2
    microbatches: int = 1


def layers_from_torch(module: Any, *, default_flops_per_parameter: float = 2.0) -> list[LayerSpec]:
    """Treat each named parameter as one group, including frozen weights."""
    result = []
    for name, parameter in module.named_parameters():
        count = prod(parameter.shape)
        result.append(
            LayerSpec(
                name,
                count,
                count * default_flops_per_parameter,
                getattr(parameter, "requires_grad", True),
            )
        )
    return result


class TrainingJob:
    """Run one training step per :meth:`run` call on simulated devices."""

    def __init__(
        self,
        sim: Simulation,
        layers: Sequence[LayerSpec] | Iterable[LayerSpec],
        *,
        config: TrainingConfig | None = None,
        devices: Sequence[Device] | None = None,
        collective_link: Link | None = None,
        name: str = "training",
    ) -> None:
        self.sim, self.layers = sim, tuple(layers)
        self.config, self.name = config or TrainingConfig(), name
        if self.config.fsdp.world_size < 1:
            raise ValueError("world_size must be positive")
        if self.config.compute_tflops <= 0:
            raise ValueError("compute_tflops must be positive")
        world = self.config.fsdp.world_size if self.config.fsdp.enabled else 1
        self.devices = tuple(
            (Device(sim, f"{name}.rank{i}") for i in range(world)) if devices is None else devices
        )
        if len(self.devices) != world:
            raise ValueError(f"expected {world} devices, got {len(self.devices)}")
        if any(device.sim is not sim for device in self.devices):
            raise ValueError("all devices must belong to the simulation")
        if not self.layers or self.config.microbatches < 1 or self.config.dtype_bytes < 1:
            raise ValueError("expected layers and positive microbatch count and dtype size")
        if len(set(self.devices)) != world:
            raise ValueError("each rank needs a distinct device")
        if collective_link is not None and collective_link.sim is not sim:
            raise ValueError("collective link belongs to another simulation")
        self.collective_link = collective_link
        self._step_id = 0
        self._steps = simpy.Resource(sim.env, capacity=1)

    @classmethod
    def from_torch(cls, sim: Simulation, module: Any, **kwargs: Any) -> TrainingJob:
        return cls(sim, layers_from_torch(module), **kwargs)

    def _duration(self, operation, layer, tokens, rank):
        if self.config.duration_model is not None:
            return self.config.duration_model(
                operation=operation, layer=layer, tokens=tokens, rank=rank
            )
        if layer is None:
            return 0
        forward = (
            layer.flops_per_token if layer.flops_per_token is not None else 2 * layer.parameters
        )
        factor = 2 if operation == "backward" else 1
        return factor * forward * tokens / (self.config.compute_tflops * 1e12)

    def _compute(self, op, layer, tokens, step, microbatch=None):
        jobs = []
        for rank, device in enumerate(self.devices):
            duration = self._duration(op, layer, tokens[rank], rank)
            jobs.append(
                device.run(
                    duration,
                    op,
                    workload=self.name,
                    step=step,
                    rank=rank,
                    layer=layer.name if layer else None,
                    microbatch=microbatch,
                    tokens=tokens[rank],
                )
            )
        return self.sim.env.all_of(jobs)

    def _collective(self, op, layer, step, microbatch):
        world = len(self.devices)
        size = (world - 1) * layer.parameters * self.config.dtype_bytes
        if size and self.collective_link is not None:
            yield self.collective_link.transfer(
                size,
                op,
                workload=self.name,
                world_size=world,
                step=step,
                layer=layer.name,
                microbatch=microbatch,
            )

    def _step(self, step, token_count):
        with self._steps.request() as request:
            yield request
            self.sim.emit("train_step_start", workload=self.name, step=step, tokens=token_count)
            world = len(self.devices)
            microbatches = self.config.microbatches
            base, extra = divmod(token_count, world * microbatches)
            for micro in range(microbatches):
                tokens = [base + (micro * world + rank < extra) for rank in range(world)]
                for layer in self.layers:
                    yield from self._collective("fsdp_all_gather", layer, step, micro)
                    yield self._compute("forward", layer, tokens, step, micro)
                for layer in reversed(self.layers):
                    if self.config.fsdp.reshard_after_forward:
                        yield from self._collective("fsdp_backward_all_gather", layer, step, micro)
                    yield self._compute("backward", layer, tokens, step, micro)
                    if layer.trainable:
                        yield from self._collective("fsdp_reduce_scatter", layer, step, micro)
            yield self._compute("optimizer", None, [token_count] * world, step)
            self.sim.emit("train_step_complete", workload=self.name, step=step, tokens=token_count)

    def run(self, *, token_count: int) -> simpy.Process:
        """Queue one optimizer step for a global token count."""
        if token_count < self.config.microbatches:
            raise ValueError("each microbatch requires at least one token")
        step = self._step_id
        self._step_id += 1
        return self.sim.env.process(self._step(step, token_count))
