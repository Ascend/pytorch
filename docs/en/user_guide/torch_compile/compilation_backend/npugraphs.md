# NPUGraphs

## Introduction

`npugraphs` is the graph capture backend of `torch.compile()`, implemented based on NPUGraph (ACLGraph) technology. NPUGraphs captures a series of NPU operations (such as Kernel calls and memory copies) into a static graph cached on the NPU device. It captures once and replays multiple times, avoiding repeated Kernel launch overhead.

When using this backend, Dynamo hands the FX Graph to NPUGraph, which automatically sinks it into an ACLGraph static graph for replay optimization, without the need to manually manage Streams and the capture process. NPUGraphs is a high-level wrapper of the NPUGraph API, automatically completing the graph capture and replay process. For finer-grained control (such as manually managing Streams, region-based capture, and safe subgraph capture under dynamic control flow), refer to the `NPUGraph` class, the `graph()` context manager, and the `make_graphed_callables` API in the [torch_npu.npu.NPUGraph](../../../developer_notes/npugraph.md) documentation.

## Application Scenarios

- Models with fixed input shapes and frequent Kernel calls.
- High-iteration training/inference tasks that require complete elimination of launch overhead.

## How to Enable

```python
compiled_model = torch.compile(model, backend="npugraphs")
```

The NPUGraphs backend has no dedicated `options` configuration items, and the backend options passed in are ignored. Frontend options such as `guard_filter_fn` are handled by Dynamo.

## Usage Example

Take the inference of a two-layer MLP as an example. The input consists of 32 samples of 128 dimensions, and the output shape is `(32, 10)`.

```python
import torch
import torch.nn as nn
import torch_npu

model = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 10))
model = model.eval().to("npu")
compiled_model = torch.compile(model, backend="npugraphs")
fixed_input = torch.randn(32, 128, device="npu")

with torch.no_grad():
    expected = model(fixed_input)
    for _ in range(4):
        # Each forward pass starts a new round of inference, allowing the graph tree to reuse the memory occupied by the output of the previous round.
        torch.compiler.cudagraph_mark_step_begin()
        output = compiled_model(fixed_input)
        torch.testing.assert_close(output, expected)
        del output
```

## Constraints

- A captured graph is replayed with the input shape at capture time. When the input shape changes, the backend may compile or capture a new graph for the new shape, or fall back to eager execution. Minimize the number of distinct shapes that appear repeatedly.
- Only NPU operators that support graph capture can be included in the graph. Use `TORCH_LOGS=cudagraphs` to view the warmup, capture, and replay status.
- Before using `mode="reduce-overhead"` of Inductor, prepare dependencies according to the corresponding compiler mode in [Inductor](inductor.md). This mode also needs to manage captured graphs for different input shapes.
