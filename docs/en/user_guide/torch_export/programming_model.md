# Programming Model

## Introduction

Model export is the core feature of `torch.export`, used to convert a dynamically executed PyTorch model into a static computation graph. By calling the `torch.export.export` interface, the framework actually executes the model once, records the operators called during the process as a static graph, and saves the input signature, shape ranges, and dynamic dimension constraints, ultimately generating an exported graph object (`ExportedProgram`). After export is complete, the original Python logic no longer participates in computation; the model executes only according to the static graph structure.

`torch.export` provides two tracing modes:

- **Non-strict mode (default, `strict=False`)**: Directly runs the Python logic and traces only the tensor computations, stitching them into a graph. It has better compatibility with complex Python code but does not validate all Python-side side effects or semantic details.
- **Strict mode (`strict=True`)**: Based on TorchDynamo, traces statement by statement strictly according to Python semantics, preserving program semantics more completely and performing strict validation, but it has many restrictions on dynamic control flow and non-tensor Python logic.

By operator granularity and decomposition stage, the exported computation graph is divided into three IR levels: the Training IR retains training-related semantics; after calling `run_decompositions`, it can be converted to an inference-oriented Inference IR; further decomposition yields the Core ATen IR, which contains only basic operators. Which level to use depends on the requirements of the downstream compilation or deployment tool.

## Application Scenarios

- **Regular export or a model with a large amount of Python logic**: Use the default Non-strict mode (`strict=False`) directly, which balances success rate and compatibility.
- **A model with a regular structure that requires strict semantic validation**: Explicitly enable Strict mode (`strict=True`) to expose code that does not conform to the static graph specification in advance.
- **Variable input sizes**: During export, declare dynamic dimensions through interfaces such as `Dim` to avoid locking the static graph to a single input shape.
- **Integration with downstream compilers or analysis tools**: Convert the exported graph to the corresponding IR level according to the downstream interface requirements.

## Usage Guide

The following table summarizes the interfaces and related capabilities in the export workflow and their TorchNPU adaptation status. For complete usage of each item, see the corresponding community documentation.

| Interface or Capability | Purpose | Special Notes | Community Documentation |
| -- | -- | -- | -- |
| `torch.export.export` | Receives the model and example inputs and returns an exported graph object (`ExportedProgram`); the number, order, and types of the example inputs determine the calling format of the exported graph, and adjusting the input structure after export requires a new export. | The interface parameters and return values are the same as the community version. | [torch.export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html) (export interface and overall usage) |
| Input/output constraints (Guard) | Fixes the nested structure (PyTree), parameter order, and default values of the inputs; type checks and attribute reads performed on the inputs inside the model are recorded as constraints, and errors are raised directly at execution time if they are not satisfied. | Same as the community version. | [Programming Model](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/programming_model.html) (constraint expression chapter) |
| Dynamic dimension declaration (`Dim`, `ShapesCollection`) | Declares variable dimensions so that a single static graph adapts to multiple input sizes. | Same as the community version; for version requirements of the new syntax, see [Constraints](#constraints). | [Expressing Dynamism](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html#expressing-dynamism), [Dim API](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/api_reference.html#torch.export.dynamic_shapes.Dim) |
| IR levels (Training, Inference, Core ATen) | Export generates the Training IR by default; for inference scenarios, call `run_decompositions` to convert to the Inference IR; when a more streamlined operator set is needed, further decompose to the Core ATen IR. | Same as the community version. | [torch.export IR Specification](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/ir_spec.html) (overall specification) |
| Joint with descriptors | Exports the forward-backward joint graph with semantic descriptors at the AOTAutograd level, making it easy to distinguish nodes such as parameters, buffers, gradients, and tangent vectors in custom graph optimization. | Same as the community version. | [Joint with descriptors](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/joint_with_descriptors.html) |
| Draft Export | When the model does not fully satisfy the export constraints, obtains a draft graph and diagnostic report to determine whether the failure is caused by unsupported Python semantics or missing operator implementations. | Same as the community version. | [Draft Export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/draft_export.html) |

## Usage Examples

Community examples are usually written for CUDA. Migrating to TorchNPU requires only two steps: import `torch_npu` to register the NPU backend, and move the model and inputs to `npu:<id>`. The rest of the code is exactly the same as the community version.

**Basic export and execution:**

```python
import torch
import torch_npu  # Register the NPU backend


class Model(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x) + 1


model = Model().to("npu:0")
args = (torch.randn(8, 4, device="npu:0"),)
ep = torch.export.export(model, args)
output = ep.module()(*args)
torch.npu.synchronize()
print(output)
```

**Specifying the tracing mode:**

Non-strict mode (`strict=False`) is used by default; if strict validation according to Python semantics is required, explicitly enable `strict=True`:

```python
ep = torch.export.export(model, args, strict=True)
```

**Declaring dynamic dimensions:**

When input sizes change, specify dynamic dimensions through `Dim` during export. The dimension name and lower/upper bounds are written into the static graph constraints; at runtime, if an input size exceeds the range, an error is raised directly:

```python
batch = torch.export.Dim("batch", min=2)
ep = torch.export.export(
    model, args, dynamic_shapes={"x": {0: batch}}
)
```

## Debugging and Verification

Problems in the export, saving, and loading stages can be located with the following debugging switches and verification steps.

**torch._logging:**

Use `torch._logging.set_logs` to control compile-time log output. The log items supported on NPU are basically the same as native PyTorch and can be enabled as needed; for parameter descriptions, see the community documentation [torch._logging.set_logs](https://docs.pytorch.org/docs/2.15/generated/torch._logging.set_logs.html).

**cudagraphs logs (NPU Graph):**

The mechanism on NPU corresponding to CUDA Graph is NPU Graph (ACL Graph), and both share the `cudagraphs` log switch. After it is enabled, when you create a graph object with `torch.npu.NPUGraph()`, capture with `torch.npu.graph(graph)`, and replay with `graph.replay()`, the log prints lifecycle records with the `NPUGRAPH` identifier (`Lifecycle` indicates graph object creation, `Capture` indicates that the graph is being captured, and `Replay` indicates replaying the captured execution sequence). The correspondence with the community code is: `torch.cuda.CUDAGraph` corresponds to `torch.npu.NPUGraph`, `torch.cuda.graph(graph)` corresponds to `torch.npu.graph(graph)`, and `replay()` must be called for replay after capture.

```python
import torch
import torch_npu  # Register the NPU backend
from torch._logging import set_logs

# Enable cudagraphs logs
set_logs(cudagraphs=True)

x = torch.randn(4, 4, device="npu:0")
graph = torch.npu.NPUGraph()
with torch.npu.graph(graph):
    y = x.sin()
graph.replay()
torch.npu.synchronize()
print(y)
```

If the captured content includes operators that are allocated or initialized for the first time (for example, the graph compiled by `torch.compile`), it is recommended to run several times outside the graph to complete initialization and compilation before capturing, so that these operations do not fall into the capture region.

You can also enable it directly through an environment variable: `TORCH_LOGS=cudagraphs python your_script.py`. When viewing the logs, search for the keyword `NPUGRAPH`.

**Synchronous execution for localization:**

By default, NPU kernels are launched and executed asynchronously, so the stack location reported when a program errors often lags behind the operator that actually failed. Set `ASCEND_LAUNCH_BLOCKING=1` to force synchronous kernel execution, which can precisely localize the error to the failing kernel:

```bash
ASCEND_LAUNCH_BLOCKING=1 python train.py
```

**NaN assertion detection:**

After setting `TORCHINDUCTOR_NAN_ASSERTS=1`, the framework automatically checks whether the output contains NaN before and after kernel execution, which helps quickly locate the source of numerical anomalies. This environment variable must be set before importing `torch`; otherwise, it does not take effect.

```python
import os

os.environ["TORCHINDUCTOR_NAN_ASSERTS"] = "1"

import torch
import torch_npu  # Register the NPU backend


@torch.compile(backend="inductor")
def f(x):
    return torch.log(x)


x = torch.tensor([1.0, -1.0], device="npu:0")  # log(-1) produces NaN
try:
    f(x)
except AssertionError as error:
    print("NaN detected:", error)
```

**Verifying export results:**

- **Locating export failures**: Prefer Draft Export to generate a diagnostic report, distinguishing whether the failure is due to unsupported syntax/control flow or to the underlying operator lacking a FakeTensor or Meta Kernel implementation.
- **Checking interface consistency**: After a successful export, check the input/output structure recorded in `ExportedProgram` to confirm that the calling convention is consistent with the original model.
- **Accuracy comparison**: On NPU, use the same set of fixed inputs to run the original model and `ep.module()` separately, and compare the outputs to confirm that the values are consistent.

## Constraints

- **The input/output structure is fixed**: After export, the number of input parameters, the nested structure, or the types cannot be changed; otherwise, a new export is required.
- **Data-dependent control flow restrictions**: Branches or loops that depend on runtime tensor values cannot be exported directly and must be rewritten with control flow operators such as `torch.cond`.
- **Operator Meta implementation requirements**: If the NPU operators involved in the model lack a FakeTensor or Meta Kernel implementation, the export stage fails, and the corresponding registration must be completed first.
- **Dynamic dimension declaration version requirements**: New syntax such as `ShapeVar`, `TensorSpec`, and `ShapesSpec` requires PyTorch 2.14 or later.

## Related Documentation

The following table lists the main community documents on the overall capabilities and specifications of torch.export, which can be read in comparison with this chapter; for the specific capabilities involved, the relevant details have been given in the corresponding items of the "Usage Guide".

| Topic | Description | Community Documentation |
| -- | -- | -- |
| torch.export | Overall description of the export workflow, dynamic shape declaration, and serialization saving and loading | [torch.export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html) |
| Programming Model | Overall description of the tracing mechanism, static and dynamic values, and constraint expression | [Programming Model](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/programming_model.html) |
| IR Specification | Composition and semantic constraints of the exported graph | [torch.export IR Specification](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/ir_spec.html) |
