# Inference simulation

`InferenceServer` models a continuously batched decoder over virtual GPUs.
Each submitted request enters a FIFO pending queue. At each prefill or decode
boundary, the server admits requests that fit both limits:

- `max_batch_tokens` bounds prefill tokens and the number of requests in a
  decode step.
- `kv_capacity_tokens` reserves the entire prompt plus requested output for
  every admitted request, including requests that have not decoded yet.

There is no polling delay. A request arriving during a compute event is seen
at the next decode boundary. `max_new_tokens=0` still performs prefill and
then completes with an empty output.

The cost hooks are called with `phase`, `batch_tokens`, `batch_size`,
`tensor_parallel`, and `active_tokens`. They return virtual seconds.

`VLLMServer.generate` accepts a prompt dictionary containing
`prompt_token_ids` and a sampling-params object or dictionary containing
`max_tokens`. It returns a SimPy event whose value is a list of
`GenerationResult` objects.

`SGLangServer.generate` accepts `input_ids` and sampling params containing
`max_new_tokens`. A single input returns one `GenerationResult`; a list of
inputs returns a list. These adapters cover the request shapes used by this
simulator. They are not drop-in compatibility layers for either framework.

## Run a request

```python
from gpu_cluster_sim import Device, Simulation
from gpu_cluster_sim.inference import SGLangServer, VLLMServer

sim = Simulation()
gpu = Device(sim, "gpu0")
first = VLLMServer(sim, [gpu])
second = SGLangServer(sim, [gpu])
a = first.generate([{"prompt_token_ids": [11, 20]}], {"max_tokens": 4})
b = second.generate(input_ids=[11, 20], sampling_params={"max_new_tokens": 2})
sim.run()
assert len(a.value[0].output_tokens) == 4
assert len(b.value.output_tokens) == 2
```

Both adapters use the same scheduling model. A text prompt uses whitespace token counts. Use token IDs when lengths matter. Each output token is a placeholder. The default cost is one millisecond per prefill batch or decode iteration. Replace it with [timing curves](calibration.md) for a specific setup. The model charges one decode iteration per requested output token.
