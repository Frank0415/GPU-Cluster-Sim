"""Continuous batching and token-based inference request adapters."""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import simpy

from .core import Device, Simulation

CostModel = Callable[..., float]


@dataclass
class InferenceConfig:
    tensor_parallel: int = 1
    max_batch_tokens: int = 8192
    kv_capacity_tokens: int = 1_000_000
    prefill_cost: CostModel | None = None
    decode_cost: CostModel | None = None


@dataclass
class GenerationResult:
    request_id: str
    prompt_tokens: int
    output_tokens: list[int]
    started_at: float
    finished_at: float
    prefill_finished_at: float

    @property
    def latency_s(self) -> float:
        return self.finished_at - self.started_at


@dataclass
class GenerationRequest:
    request_id: str
    prompt_tokens: int
    max_new_tokens: int
    arrival_at: float
    done: simpy.Event
    output_tokens: list[int] = field(default_factory=list)
    result: GenerationResult | None = None
    _prefill_finished_at: float = 0.0

    @property
    def finished(self) -> bool:
        return self.result is not None


class InferenceServer:
    """Continuous-batching decoder running on virtual devices."""

    def __init__(
        self,
        sim: Simulation,
        devices: Sequence[Device],
        config: InferenceConfig | None = None,
        *,
        name: str = "inference",
    ):
        if (
            not devices
            or len(set(devices)) != len(devices)
            or any(d.sim is not sim for d in devices)
        ):
            raise ValueError("expected distinct devices from this simulation")
        self.sim, self.devices = sim, tuple(devices)
        self.config = config or InferenceConfig()
        if self.config.tensor_parallel != len(self.devices):
            raise ValueError("tensor_parallel must equal the number of devices")
        if self.config.kv_capacity_tokens < 1 or self.config.max_batch_tokens < 1:
            raise ValueError("token capacities must be positive")
        self.name, self._ids = name, itertools.count(1)
        self._pending: deque[GenerationRequest] = deque()
        self._active: list[GenerationRequest] = []
        self._requests: set[str] = set()
        self._active_kv = 0
        self._worker = None

    @staticmethod
    def _tokens(prompt: str | Sequence[int]) -> int:
        return len(prompt.split()) if isinstance(prompt, str) else len(prompt)

    def submit(
        self,
        prompt: str | Sequence[int],
        max_new_tokens: int = 32,
        *,
        request_id: str | None = None,
    ) -> GenerationRequest:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        rid = request_id or f"request-{next(self._ids)}"
        if rid in self._requests:
            raise ValueError(f"duplicate request id: {rid}")
        req = GenerationRequest(
            rid, self._tokens(prompt), max_new_tokens, self.sim.now, self.sim.env.event()
        )
        if req.prompt_tokens > self.config.max_batch_tokens:
            raise ValueError("prompt exceeds max_batch_tokens")
        if req.prompt_tokens + max_new_tokens > self.config.kv_capacity_tokens:
            raise ValueError("request exceeds KV capacity")
        self._pending.append(req)
        self._requests.add(rid)
        self._ensure_worker()
        self.sim.emit(
            "inference_request",
            server=self.name,
            request_id=rid,
            prompt_tokens=req.prompt_tokens,
            max_new_tokens=max_new_tokens,
        )
        return req

    def _ensure_worker(self) -> None:
        if self._worker is None or self._worker.triggered:
            self._worker = self.sim.env.process(self._serve())

    def _cost(
        self, phase: str, *, batch_tokens: int, batch_size: int, active_tokens: int = 0
    ) -> float:
        fn = self.config.prefill_cost if phase == "prefill" else self.config.decode_cost
        value = (
            fn(
                phase=phase,
                batch_tokens=batch_tokens,
                batch_size=batch_size,
                tensor_parallel=self.config.tensor_parallel,
                active_tokens=active_tokens,
            )
            if fn
            else 0.001
        )
        if value < 0:
            raise ValueError(f"{phase} cost must be non-negative")
        return float(value)

    def _compute(self, duration: float, op: str, **fields):
        return self.sim.compute(self.devices, duration, op, server=self.name, **fields)

    def _admit(self) -> list[GenerationRequest]:
        """Reserve full prompt plus output KV in FIFO order at a boundary."""
        batch: list[GenerationRequest] = []
        prompt_tokens = 0
        batch_kv = 0
        while self._pending and len(self._active) + len(batch) < self.config.max_batch_tokens:
            req = self._pending[0]
            needed = req.prompt_tokens + req.max_new_tokens
            if self._active_kv + batch_kv + needed > self.config.kv_capacity_tokens:
                break
            if prompt_tokens + req.prompt_tokens > self.config.max_batch_tokens and batch:
                break
            self._pending.popleft()
            batch.append(req)
            prompt_tokens += req.prompt_tokens
            batch_kv += needed
        self._active.extend(batch)
        self._active_kv += batch_kv
        return batch

    def _finish(self, req: GenerationRequest) -> None:
        req.result = GenerationResult(
            req.request_id,
            req.prompt_tokens,
            req.output_tokens,
            req.arrival_at,
            self.sim.now,
            req._prefill_finished_at,
        )
        self._requests.remove(req.request_id)
        req.done.succeed(req.result)
        self._active_kv -= req.prompt_tokens + req.max_new_tokens
        self.sim.emit(
            "inference_complete",
            server=self.name,
            request_id=req.request_id,
            output_tokens=len(req.output_tokens),
        )

    def _serve(self):
        while self._pending or self._active:
            admitted = self._admit()
            if admitted:
                prompt_tokens = sum(req.prompt_tokens for req in admitted)
                if prompt_tokens:
                    yield self._compute(
                        self._cost("prefill", batch_tokens=prompt_tokens, batch_size=len(admitted)),
                        "prefill",
                        batch_size=len(admitted),
                        batch_tokens=prompt_tokens,
                    )
                for req in admitted:
                    req._prefill_finished_at = self.sim.now
                    self.sim.emit(
                        "inference_prefill_complete", server=self.name, request_id=req.request_id
                    )
                    if req.max_new_tokens == 0:
                        self._finish(req)
                self._active[:] = [req for req in self._active if not req.finished]
            if not self._active:
                continue
            decode_batch = self._active[: self.config.max_batch_tokens]
            yield self._compute(
                self._cost(
                    "decode",
                    batch_tokens=len(decode_batch),
                    batch_size=len(decode_batch),
                    active_tokens=sum(
                        req.prompt_tokens + len(req.output_tokens) for req in decode_batch
                    ),
                ),
                "decode",
                batch_size=len(decode_batch),
            )
            for req in decode_batch:
                req.output_tokens.append(len(req.output_tokens))
                if len(req.output_tokens) >= req.max_new_tokens:
                    self._finish(req)
            self._active[:] = [req for req in self._active if not req.finished]
        self._worker = None

    def _batch(self, inputs, limit):
        events = [self.submit(ids, limit).done for ids in inputs]

        def collect():
            yield self.sim.env.all_of(events)
            return [event.value for event in events]

        return self.sim.env.process(collect())


def _sampling_value(params, name: str, default: int) -> int:
    value = (
        params.get(name, default) if isinstance(params, dict) else getattr(params, name, default)
    )
    return int(value)


class VLLMServer(InferenceServer):
    """vLLM-shaped adapter for prompt-token-id dictionaries."""

    def generate(self, prompts, sampling_params):
        items = prompts if isinstance(prompts, list) else [prompts]
        inputs = [item["prompt_token_ids"] if isinstance(item, dict) else item for item in items]
        return self._batch(inputs, _sampling_value(sampling_params, "max_tokens", 16))


class SGLangServer(InferenceServer):
    """SGLang-shaped adapter for one or more token-id inputs."""

    def generate(self, *, input_ids, sampling_params=None):
        limit = _sampling_value(sampling_params, "max_new_tokens", 16)
        if input_ids and isinstance(input_ids[0], Sequence):
            return self._batch(input_ids, limit)
        return self.submit(input_ids, limit).done
