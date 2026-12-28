# FXRT

## Introduction

FXRT is the inference graph runtime provided by TorchNPU. After Dynamo captures the FX Graph, Inductor can compile the operators and then hand the graph to FXRT for execution. You can also use `backend="fxrt"` to let FXRT directly execute the captured FX graph.

Using FXRT requires installing TorchNPU that includes the FXRT component. When building from source, keep the default FXRT build options.

It is recommended to use FXRT as an accelerated runtime for Inductor. Alternatively, with a custom backend, FXRT executes only the FX Graph captured by Dynamo, without Inductor operator fusion and code generation.

## Application Scenarios

- **Accelerated runtime for Inductor (recommended)**: After Inductor completes operator fusion and code generation, FXRT executes the host graph.
- **Custom backend**: Executes only the FX Graph captured by Dynamo, without Inductor operator fusion and code generation.

Both application scenarios support the following execution modes:

| Mode | Configuration | Description |
| - | - | - |
| Default execution mode | Not set, or `TORCH_NPU_FXRT_EXECUTOR=default` | Uses the default FXRT executor. |
| GERT execution mode | `TORCH_NPU_FXRT_EXECUTOR=GERT` | Uses the `GERT` executor, which requires CANN 9.3.0 or later. |

Environment variables are read at graph compilation time and must be set before the compiled object is first executed. For value descriptions, see [TORCH_NPU_FXRT_EXECUTOR](../../../api/environment_variable/inductor/TORCH_NPU_FXRT_EXECUTOR.md).

## How to Enable

- **As an accelerated runtime for Inductor (recommended)**: `options={"fxrt": True}` applies only to this `torch.compile()` call:

  ```python
  compiled_model = torch.compile(model, backend="inductor", options={"fxrt": True})
  ```

- **Enable within a scope**: The configuration is restored after exiting the `with` block, and compiled objects already created within the scope can be executed for the first time outside the scope:

  ```python
  import torch_npu._inductor  # Register the FXRT configuration item
  from torch._inductor import config

  with config.patch({"fxrt": True}):
      compiled_model = torch.compile(model, backend="inductor")
  ```

- **Set the default value for subsequent compilations**: Inductor compiled objects created later in the current context read this value until the configuration is modified again:

  ```python
  import torch_npu._inductor  # Register the FXRT configuration item
  from torch._inductor import config

  config.fxrt = True
  compiled_model = torch.compile(model, backend="inductor")
  ```

- **As a custom backend of `torch.compile()`**: `backend="fxrt"` hands the FX Graph captured by Dynamo directly to FXRT. This backend is loaded when it is first selected; `import torch_npu` alone does not load FXRT:

  ```python
  compiled_model = torch.compile(model, backend="fxrt")
  ```

## Usage Examples

**Example 1: As an accelerated runtime for Inductor**

```python
import torch
import torch.nn as nn
import torch_npu

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

model = SimpleMLP().npu()
compiled_model = torch.compile(model, backend="inductor", options={"fxrt": True})

x = torch.randn(32, 128).npu()
output = compiled_model(x)
```

**Example 2: As a custom backend of `torch.compile()`**

```python
import torch
import torch_npu


def model(x, y):
    return torch.relu((x + y).view(4, -1))


x = torch.randn(2, 8).npu()
y = torch.randn(2, 8).npu()

compiled_model = torch.compile(model, backend="fxrt")
with torch.no_grad():
    output = compiled_model(x, y)
print(output.shape)
```

## Constraints

- When `torch.compile()` creates a compiled object, it records the FXRT configuration at that time; modifying the configuration later does not affect already created compiled objects.
- When the configuration is `GERT`, CANN 9.3.0 or later is required. The only valid values are `default` and `GERT`; other values cause an error.
