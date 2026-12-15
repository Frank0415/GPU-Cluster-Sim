"""Sample-based execution timing, independent of scheduling policy."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import simpy

from .core import Device, Simulation


class HardwareTiming:
    """Execute a batch on one device group. Only completion events leave this model."""

    def __init__(
        self,
        sim: Simulation,
        *,
        samples_per_second: float,
        inference_ratio: float = 1.0,
        alpha: float = 0.015,
        seed: int = 0,
        jitter: bool = True,
    ):
        if not all(0 < x < math.inf for x in (samples_per_second, inference_ratio)):
            raise ValueError("rates must be finite and positive")
        if not 0 <= alpha < 1:
            raise ValueError("alpha must be in [0, 1)")
        self._sim = sim
        self._training = samples_per_second
        self._inference = samples_per_second * inference_ratio
        if not 0 < self._inference < math.inf:
            raise ValueError("invalid effective inference rate")
        self._alpha = alpha
        self._phase = (seed % 97) * 0.064
        self._rng = (random.Random(seed * 17 + 101), random.Random(seed * 31 + 211))
        self._calls = [0, 0]
        self._jitter = jitter

    def _factor(self, stream: int) -> float:
        if not self._jitter:
            return 1.0
        self._calls[stream] += 1
        period = (4000, 1200)[stream]
        wave = math.sin(math.tau * self._calls[stream] / period + self._phase)
        drift = 1 + (0.012 if stream == 0 else -0.012) * wave
        return min(1.03, max(0.97, drift * self._rng[stream].uniform(0.982, 1.018)))

    def infer(self, devices: Sequence[Device], samples: int) -> simpy.Event:
        """Run one tensor-parallel inference batch."""
        return self._execute(devices, samples, 0, self._inference)

    def train(self, devices: Sequence[Device], samples: int) -> simpy.Event:
        """Run one synchronized data-parallel update over a global batch."""
        efficiency = 1 - self._alpha * (len(devices) - 1)
        if efficiency <= 0:
            raise ValueError("nonpositive efficiency for this training width")
        return self._execute(devices, samples, 1, self._training * efficiency)

    def _execute(self, devices, samples, stream, rate):
        if not devices or not isinstance(samples, int) or samples < 1:
            raise ValueError("expected a device group and a positive sample count")
        seconds = samples * self._factor(stream) / (len(devices) * rate)
        return self._sim.compute(devices, seconds, ("prefill", "train")[stream], samples=samples)
