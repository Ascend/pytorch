# NPUGraph_EX

## Introduction

NPUGraph_EX is a lightweight, high-performance graph backend. It integrates the ACLGraph graph sinking and scheduling capability, and superimposes NPU-affinity graph optimization and compilation cache reuse capabilities on the PyTorch FX graph, further accelerating the compilation and running of large models on NPUs.

The core advantages of the NPUGraph_EX backend:

- **Graph sinking scheduling**: Based on ACLGraph, implements static graph capture and replay of NPU operations, eliminating kernel launch overhead.
- **FX graph optimization**: Performs NPU-affinity graph optimization at the PyTorch FX graph level, reducing redundant computation and memory access.
- **Compilation cache reuse**: Supports caching and reuse of compilation results, avoiding the overhead of repeated compilation.
- **Service framework integration**: Integrates quickly and seamlessly with mainstream service frameworks, facilitating large model inference deployment.

> [!NOTICE]
>
> - Before using the NPUGraph_EX backend, install the TorchNPU plugin and the `packaging` library for the corresponding Python version (version 21.3 or later). Some NPUGraph_EX Python code relies on the `packaging` library for version comparison. If the library is missing from the environment, the first compilation reports "ModuleNotFoundError: No module named 'packaging'" and is wrapped by PyTorch as "BackendCompilerFailed".
>    Please run `python -m pip install "packaging>=21.3"` in the Python environment where the model runs.

## Application Scenarios

The NPUGraph_EX backend is suitable for large model inference scenarios. It further accelerates compilation and running through graph optimization and cache reuse, and integrates quickly with mainstream service frameworks.

## How to Enable

```python
compiled_model = torch.compile(model, backend="npugraph_ex")
```

For the compilation options supported by NPUGraph_EX (the `options` parameter) and detailed usage guidance, refer to [npugraph_ex backend](https://gitcode.com/Ascend/torchair/blob/26.3.0/docs/en/npugraph_ex/npugraph_ex.md) in *TorchAir*.

## Calling Example

```python
import torch
import torch.nn as nn
import torch_npu

# 1. Define the model
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

# 2. Compile the model (specify the npugraph_ex backend)
model = SimpleMLP().npu()
compiled_model = torch.compile(
    model,
    backend="npugraph_ex"  # Key: enable NPUGraph_EX optimization
)

# 3. Fixed-shape forward inference; the output shape is (32, 10).
input_data = torch.randn(32, 128, device="npu")

with torch.no_grad():
    for _ in range(1000):
        torch.compiler.cudagraph_mark_step_begin()
        output = compiled_model(input_data)
        del output
```

## Constraint Description

1. Optimizers are usually not included in the graph. The optimizer's `step()` contains Python-side dynamic logic (such as learning rate scheduling, gradient accumulation, and adaptive update rules), which is difficult to capture in a static graph.
2. To update operator parameters during graph replay, refer to the [NPUGraph_EX Usage Guide](https://gitcode.com/Ascend/torchair/blob/26.3.0/docs/en/npugraph_ex/npugraph_ex.md) to check the graph update interfaces and operators supported by the current version.
3. Primarily targeting online inference scenarios; capturing the backward process into graphs and capturing random number operators are not supported for now.
4. The constraints are consistent with the native torch.cuda.CUDAGraph interface, for example, stream sync and dynamic control flow are not supported.
5. It is recommended to set the `fullgraph` parameter to True. If the compiler encounters code that cannot be traced into a single computation graph (i.e., a "graph break"), an error is raised.
6. Ascend NPU does not support the `mode` parameter for now; pass function configurations through the `options` parameter.
7. It is recommended to first run `torch.compile(backend="aot_eager", fullgraph=True)` to verify that the script can be captured into a graph normally. If this step fails, the script or operators themselves do not meet the usage conditions of `backend="npugraph_ex"`.

## Reference Documentation

This page only provides the minimal example and general constraints of the NPUGraph_EX backend from the torch.compile perspective. The complete set of functions supported by `options`, the specific constraints and configuration methods of each function, problem localization methods, and API references are maintained in the "[npugraph_ex](https://gitcode.com/Ascend/torchair/blob/26.3.0/docs/en/npugraph_ex/quick_start.md)" chapter in *TorchAir*. See the following content.

- [npugraph_ex Quick Start](https://gitcode.com/Ascend/torchair/blob/26.3.0/docs/en/npugraph_ex/quick_start.md): Usage constraints, description of torch.compile parameters in aclgraph mode, lists of basic/advanced/DFX functions, problem localization, and function extension.
- [Basic Functions](https://gitcode.com/Ascend/torchair/blob/26.3.0/docs/en/npugraph_ex/basic/basic.md): Functions such as force_eager, force_recapture, FX graph optimization Pass, memory reuse, static kernel compilation, fixed weight-type input addresses, and collective communication graph capture, along with their respective constraints.
- [Advanced Functions](https://gitcode.com/Ascend/torchair/blob/26.3.0/docs/en/npugraph_ex/advanced/advanced.md): Functions such as model compilation cache, multi-stream expression, AI Core and Vector Core core limiting, custom FX graph optimization Pass, and SuperKernel, along with their respective constraints.
- [DFX Functions](https://gitcode.com/Ascend/torchair/blob/26.3.0/docs/en/npugraph_ex/dfx/dfx.md): Saving graph compilation debug information, operator Data Dump, and multi-stream concurrency deadlock detection.
- [API Reference](https://gitcode.com/Ascend/torchair/blob/26.3.0/docs/en/npugraph_ex/api/api.md): torch.npu.npugraph_ex, compile_fx, CompilerConfig, register_replacement, and the scope interface.
