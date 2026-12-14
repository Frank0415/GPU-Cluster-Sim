import pytest

from gpu_cluster_sim.core import Device, Simulation
from gpu_cluster_sim.inference import InferenceConfig, InferenceServer, SGLangServer, VLLMServer


def server(**kwargs):
    sim = Simulation()
    devices = [Device(sim, f"gpu{i}") for i in range(kwargs.get("tp", 1))]
    config = InferenceConfig(tensor_parallel=len(devices), **kwargs.get("config", {}))
    return sim, InferenceServer(sim, devices, config)


def test_zero_decode_finishes_after_prefill():
    sim, srv = server(config={"prefill_cost": lambda **_: 2.0})
    req = srv.submit([1, 2], 0)
    sim.run(req.done)
    assert req.result.output_tokens == []
    assert req.result.prefill_finished_at == 2.0


def test_inflight_arrival_is_admitted_at_decode_boundary():
    sim, srv = server(config={"prefill_cost": lambda **_: 1.0, "decode_cost": lambda **_: 1.0})
    first = srv.submit([1], 2, request_id="first")
    sim.run(until=1.5)
    later = srv.submit([1], 1, request_id="later")
    sim.run()
    assert first.result.finished_at == 4.0
    assert later.result.prefill_finished_at == 3.0


def test_kv_pressure_preserves_fifo_and_reserves_full_output():
    sim, srv = server(
        config={
            "kv_capacity_tokens": 6,
            "prefill_cost": lambda **_: 1.0,
            "decode_cost": lambda **_: 1.0,
        }
    )
    first = srv.submit([1, 2], 2, request_id="first")
    second = srv.submit([3], 2, request_id="second")
    sim.run()
    assert first.result.finished_at < second.result.finished_at


def test_tensor_parallel_and_cost_hook():
    seen = []

    def cost(**kwargs):
        seen.append(kwargs)
        return 0.5

    sim, srv = server(tp=2, config={"prefill_cost": cost, "decode_cost": cost})
    req = srv.submit([1], 1)
    sim.run(req.done)
    assert seen[0]["tensor_parallel"] == 2
    assert {item["phase"] for item in seen} == {"prefill", "decode"}


def test_vllm_request_format_with_attribute_sampling_params():
    sim = Simulation()
    srv = VLLMServer(sim, [Device(sim, "gpu")])
    params = type("Params", (), {"max_tokens": 2})()
    event = srv.generate([{"prompt_token_ids": [1, 2]}], params)
    results = sim.run(event)
    assert len(results) == 1 and len(results[0].output_tokens) == 2


def test_sglang_single_input_and_dict_sampling_params():
    sim = Simulation()
    srv = SGLangServer(sim, [Device(sim, "gpu")])
    event = srv.generate(input_ids=[1, 2], sampling_params={"max_new_tokens": 1})
    result = sim.run(event)
    assert result.prompt_tokens == 2
    assert len(result.output_tokens) == 1


def test_invalid_request_capacity_is_rejected():
    _sim, srv = server(config={"kv_capacity_tokens": 2})
    with pytest.raises(ValueError):
        srv.submit([1], 2)
