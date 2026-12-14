# Programming Model

## Introduction

Model export is the core feature of `torch.export`, used to convert a dynamically executed PyTorch model into a static computation graph. By calling the `torch.export.export` interface, the framework actually executes the model once and records the operators invoked during the process into a static graph, while saving the input signature, shape ranges, and dynamic dimension constraints, ultimately producing an exported graph object (`ExportedProgram`). After export completes, the original Python logic no longer participates in computation, and the model executes only according to the static graph structure.

`torch.export` provides two tracing modes:

- **Non-strict mode (default, `strict=False`)**: Runs Python logic directly, tracing only the tensor computations within it and assembling them into a graph. It offers better compatibility with complex Python code but does not validate all Python-side side effects or semantic details.
- **Strict mode (`strict=True`)**: Traces statement by statement strictly according to Python semantics based on TorchDynamo, preserving program semantics more completely and performing strict validation, but imposes more restrictions on dynamic control flow and non-tensor Python logic.

By operator granularity and decomposition stage, the exported computation graph is divided into three IR levels: Training IR preserves training-related semantics; calling `run_decompositions` converts it to the inference-oriented Inference IR; further decomposition yields Core ATen IR containing only basic operators. Which level to use depends on the requirements of the downstream compilation or deployment tools.

## Application Scenarios

- **Routine export or models containing substantial Python logic**: Use the default Non-strict mode (`strict=False`) directly, balancing success rate and compatibility.
- **Models with regular structures requiring strict semantic validation**: Explicitly enable Strict mode (`strict=True`) to expose constructs that do not conform to the static graph specification early.
- **Variable input sizes**: Declare dynamic dimensions through interfaces such as `Dim` during export, preventing the static graph from being locked to a single input shape.
- **Integrating with downstream compilers or analysis tools**: Convert the exported graph to the corresponding IR level as required by the downstream interfaces.

## Usage Guide

The following table summarizes the interfaces and related capabilities in the export workflow and their TorchNPU adaptation status. For the complete usage of each item, refer to the corresponding community documentation.

| Interface or Capability | Function | Special Notes | Community Documentation |
| -- | -- | -- | -- |
| `torch.export.export` | Accepts a model and example inputs and returns an exported graph object (`ExportedProgram`). The number, order, and types of the example inputs determine the calling convention of the exported graph; adjusting the input structure after export requires re-exporting. | The interface parameters and return values are consistent with the community. | [torch.export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html) (export interface and overall usage) |
| Input/output constraints (Guard) | Fixes the nested structure of inputs (PyTree), parameter order, and default values. Type checks and attribute reads performed on inputs inside the model are recorded as constraints, and violations at execution time raise errors directly. | Consistent with the community. | [Programming Model](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/programming_model.html) (constraint expression section) |
| Dynamic dimension declaration (`Dim`, `ShapesCollection`) | Declares variable dimensions so that a single static graph can accommodate multiple input sizes. | Consistent with the community; for the version requirements of the new syntax, see [Constraints](#constraints). | [Dynamism Description](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html#expressing-dynamism), [Dim API](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/api_reference.html#torch.export.dynamic_shapes.Dim) |
| IR levels (Training, Inference, Core ATen) | Export generates Training IR by default; for inference scenarios, call `run_decompositions` to convert to Inference IR; when a more compact operator set is needed, further decompose to Core ATen IR. | Consistent with the community. | [torch.export IR Specification](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/ir_spec.html) (overall specification) |
| Joint with descriptors | Exports a joint forward-backward graph (Joint Graph) with semantic descriptors at the AOTAutograd level, making it easier to distinguish nodes such as parameters, buffers, gradients, and tangent vectors in custom graph optimizations. | Consistent with the community. | [Joint with descriptors](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/joint_with_descriptors.html) |
| Draft Export | When the model does not yet fully satisfy the export constraints, obtains a draft graph and diagnostic report to determine whether the failure is caused by unsupported Python semantics or missing operator implementations. | Consistent with the community. | [Draft Export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/draft_export.html) |

## Usage Examples

Community examples are usually written based on CUDA. Migrating them to TorchNPU requires only two steps: import `torch_npu` to register the NPU backend, and migrate the model and inputs to `npu:<id>`. Everything else is exactly the same as in the community.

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

Non-strict mode (`strict=False`) is used by default; to perform strict validation according to Python semantics, explicitly enable `strict=True`:

```python
ep = torch.export.export(model, args, strict=True)
```

**Declaring dynamic dimensions:**

When the input size varies, specify dynamic dimensions with `Dim` during the export phase. The name and bounds of the dimension are written into the static graph constraints. At runtime, if the input size exceeds the range, an error is raised directly:

```python
batch = torch.export.Dim("batch", min=2)
ep = torch.export.export(
    model, args, dynamic_shapes={"x": {0: batch}}
)
```

## Debugging and Verification

Issues at each stage of export, saving, and loading can be located with the following debug switches and verification steps.

**torch._logging:**

Control compile-time log output with `torch._logging.set_logs`. The log items supported on NPUs are basically the same as those of native PyTorch and can be enabled as needed. For parameter descriptions, see the community documentation [torch._logging.set_logs](https://docs.pytorch.org/docs/2.15/generated/torch._logging.set_logs.html).

**cudagraphs logs (NPU Graph):**

On NPUs, the mechanism corresponding to CUDA Graph is NPU Graph (ACL Graph), and the two share the `cudagraphs` log switch. After enabling it, when you create a graph object with `torch.npu.NPUGraph()`, capture with `torch.npu.graph(graph)`, and replay with `graph.replay()`, lifecycle records marked with the `NPUGRAPH` identifier are printed in the logs (`Lifecycle` indicates graph object creation, `Capture` indicates that a graph is being captured, and `Replay` indicates replaying the captured execution sequence). The correspondence with the community usage is: `torch.cuda.CUDAGraph` corresponds to `torch.npu.NPUGraph`, and `torch.cuda.graph(graph)` corresponds to `torch.npu.graph(graph)`; after capture, `replay()` must be called in both cases.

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

If the captured content includes operators with first-time allocation or first-time initialization (for example, a graph compiled by `torch.compile`), it is recommended to execute several times outside the graph to complete initialization and compilation before capturing, so that these operations do not fall into the capture range.

You can also enable it directly through the environment variable: `TORCH_LOGS=cudagraphs python your_script.py`. When viewing the logs, simply search for the keyword `NPUGRAPH`.

**Locating issues with synchronous execution:**

By default, NPU Kernels are dispatched and executed asynchronously, so the stack position in the error report often lags behind the operator that actually failed. Setting `ASCEND_LAUNCH_BLOCKING=1` forces synchronous Kernel execution, pinpointing the error to the failing Kernel:

```bash
ASCEND_LAUNCH_BLOCKING=1 python train.py
```

**NaN assertion detection:**

After setting `TORCHINDUCTOR_NAN_ASSERTS=1`, the framework automatically checks whether outputs contain NaN before and after Kernel execution, helping to quickly locate the source of numerical anomalies. This environment variable must be set before importing `torch`; otherwise, it will not take effect.

```python
import os

os.environ["TORCHINDUCTOR_NAN_ASSERTS"] = "1"

import torch
import torch_npu  # Register the NPU backend


@torch.compile(backend="inductor")
def f(x):
    return torch.log(x)


x = torch.tensor([1.0, -1.0], device="npu:0")  # log(-1) will produce NaN
try:
    f(x)
except AssertionError as error:
    print("NaN detected:", error)
```

**Export result verification:**

- **Locating export failures**: Use Draft Export first to generate a diagnostic report, distinguishing whether the failure is due to unsupported syntax/control flow or missing Meta implementations of underlying operators.
- **Interface consistency check**: After a successful export, check the input/output structure recorded in `ExportedProgram` to confirm that it matches the calling convention of the original model.
- **Precision comparison**: On the NPU, run the original model and `ep.module()` separately with the same set of fixed inputs, and compare their outputs to confirm that the values are identical.

## Constraints

- **Fixed input/output structure**: The number, nested structure, or types of input parameters cannot be changed after export; otherwise, re-exporting is required.
- **Data-dependent control flow restrictions**: Branches or loops that depend on runtime tensor values cannot be exported directly and must be rewritten with control flow operators such as `torch.cond`.
- **Operator Meta implementation requirements**: If the NPU operators involved in the model lack FakeTensor or Meta Kernel implementations, export fails at the export stage; the corresponding registrations must be completed first.
- **Dynamic dimension declaration version requirements**: New syntax such as `ShapeVar`, `TensorSpec`, and `ShapesSpec` requires PyTorch 2.14 or later.

## Reference Documentation

The following table lists the primary community documentation on the overall capabilities and specifications of torch.export, which can be read alongside this chapter for reference; the specific capabilities covered by the documents have their relevant details given in the corresponding entries under Usage Guide.

| Topic | Description | Community Documentation |
| -- | -- | -- |
| torch.export | Overall description of the export workflow, dynamic shape declaration, and serialized saving and loading | [torch.export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html) |
| Programming Model | Overall description of the tracing mechanism, static and dynamic values, and constraint expression | [Programming Model](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/programming_model.html) |
| IR Specification | Composition and semantic constraints of the exported graph | [torch.export IR Specification](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/ir_spec.html) |
