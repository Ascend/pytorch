# Symbolic Feature Introduction

When model input shapes change frequently, you can use the Symbolic feature so that multiple input shapes reuse the compilation result. This document describes how to use the feature, as well as the configuration and fallback mechanism of dynamic shape grouped autotune.

## Feature Overview

Symbolic is a core feature of the PyTorch Ascend extension for handling dynamic shape inputs. By using symbolic variables (SymInt/SymFloat) to represent dimensions that are unknown at compilation time, the compiler can dynamically adapt the kernel implementation at runtime based on the actual input shapes, achieving the compilation optimization of "compile once, reuse for multiple shapes".

Main functions include:

- Supports dynamic shape scenarios where input shapes change at runtime.
- Reduces repeated compilation caused by shape changes through symbolic variable technology.
- Deeply integrates with PyTorch Dynamo to provide transparent compilation optimization.
- Optimizes kernel selection and resource allocation under dynamic shapes.

## Basic Concepts

### Symbolic Variables

A symbolic variable is a special type in the PyTorch compilation framework for representing unknown shape dimensions. Unlike static compilation that uses concrete integer values, symbolic variables allow the compiler to perform graph analysis and optimization without knowing the concrete values.

```python
import torch
import torch_npu

# Define the model
def model_fn(x):
    return torch.relu(x)

# Use dynamic=True to enable symbolic compilation
compiled_fn = torch.compile(
    model_fn, 
    backend='inductor', 
    dynamic=True  # Enable symbolic processing
)

# Recompilation is not required even when input shapes change
x1 = torch.randn(32, 128, device="npu")
x2 = torch.randn(64, 256, device="npu")  # Different shapes share the compilation result

out1 = compiled_fn(x1)
out2 = compiled_fn(x2)
```

### Dynamic Compilation Modes

| Mode | Parameter Setting | Feature | Applicable Scenario |
|------|----------|------|----------|
| Static compilation | `dynamic=False` | Determines all shapes at compilation time | Scenarios with fixed shapes |
| Symbolic compilation | `dynamic=True` | Uses symbolic variables to handle unknown shapes | Scenarios with dynamically changing shapes |
| Automatic mode | `dynamic=None` | Determined automatically by the framework | General scenarios where the shape change pattern is uncertain |

## How to Use

### Basic Usage

Enable the symbolic feature through the `dynamic` parameter of `torch.compile`:

```python
import torch
import torch_npu

# Define the model
def model_fn(A, B):
    return torch.matmul(A, B)

# Enable symbolic compilation
compiled_fn = torch.compile(
    model_fn, 
    backend='inductor', 
    dynamic=True
)

# Use the compiled model
A = torch.randn(32, 64, device="npu")
B = torch.randn(64, 128, device="npu")
out = compiled_fn(A, B)
```

### Compilation Modes in Detail

#### dynamic=False (Static Compilation)

The static compilation mode determines the shape of all tensors at compilation time. It applies to scenarios with fixed shapes and achieves the best compilation optimization results.

```python
import torch
import torch_npu

# Define the model
def model_fn(A, B):
    return torch.matmul(A, B)

# Use static compilation
compiled_fn = torch.compile(
    model_fn, 
    backend='inductor', 
    dynamic=False  # Static compilation
)

# Input shapes are fixed
A = torch.randn(32, 64, device="npu")
B = torch.randn(64, 128, device="npu")
out = compiled_fn(A, B)
```

**Applicable scenarios**:

- Input shapes are completely fixed during model inference.
- Extreme performance is required and shapes change infrequently.
- The deployment environment has limited resources and runtime overhead must be minimized.
- Batch inference tasks in production environments.

#### dynamic=True (Symbolic Compilation)

The symbolic compilation mode uses symbolic variables to represent unknown dimensions and allows the runtime to dynamically adapt to the actual input shapes.

```python
import torch
import torch_npu

# Define the model
def model_fn(x):
    return torch.nn.functional.relu(x)

# Use symbolic compilation
compiled_fn = torch.compile(
    model_fn, 
    backend='inductor', 
    dynamic=True  # Symbolic compilation
)

# Test inputs with different shapes
shapes = [(16, 128), (32, 128), (64, 256), (128, 512)]
for shape in shapes:
    x = torch.randn(shape, device="npu")
    out = compiled_fn(x)
    print(f"Input shape: {x.shape}, Output shape: {out.shape}")
```

**Applicable scenarios**:

- Input shapes change dynamically at runtime and all possible values cannot be predicted.
- Real runtime shape changes must be supported.
- Large language model inference (BatchSize and SequenceLength change frequently).
- Multimodal models (processing images of different resolutions or text of different lengths).
- API services or online inference systems (that must process inputs of different sizes from user requests).

#### dynamic=None (Automatic Mode)

In automatic mode, the framework automatically determines whether to enable dynamic shape support. When set to `None`, the PyTorch compiler automatically selects the optimal compilation strategy based on the model characteristics and input conditions.

```python
import torch
import torch_npu

# Define the model
def model_fn(x):
    return torch.nn.functional.relu(x)

# Use automatic mode
compiled_fn = torch.compile(
    model_fn, 
    backend='inductor', 
    dynamic=None  # Automatic mode
)
```

**Applicable scenarios**:

- The shape change pattern is uncertain and you want the framework to handle it automatically.
- Hybrid scenarios where some modules have fixed shapes and others have changing shapes.
- Rapid prototyping and experimentation stages where manual tuning is not required.
- General inference services where the range of input shape changes is uncertain.
- Migrating PyTorch models to Ascend NPU with the expectation of out-of-the-box use.

**Working principle**:

- The framework analyzes the model computation graph and dependencies.
- For shape-sensitive operators, symbolic processing is enabled automatically.
- For operators with fixed shapes, static compilation is retained to achieve the best performance.
- Balances compilation flexibility and runtime performance.

**Recommendations**:

```python
import torch
import torch_npu

# Scenario 1: during development and debugging, use automatic mode for quick validation
def model_fn(x):
    return torch.nn.functional.relu(x)

compiled_model = torch.compile(model_fn, backend='inductor', dynamic=None)

# Scenario 2: in production, select a fixed mode based on actual shape characteristics
if is_production and shapes_are_fixed:
    compiled_model = torch.compile(model_fn, backend='inductor', dynamic=False)
else:
    compiled_model = torch.compile(model_fn, backend='inductor', dynamic=None)
```

## Dynamic Shape Grouped Autotune (Symbolic Grouped Autotune)

### Feature Overview

In the Symbolic (dynamic shape) compilation scenario, the same Triton kernel may be invoked with multiple different runtime shapes. The default autotune process performs a separate benchmark for each actual shape. As shapes vary more, the repeated compilation and tuning overhead increases, and the kernel performance under dynamic shapes degrades noticeably.

Dynamic shape grouped autotune divides the runtime shape space into multiple groups (buckets) based on shape characteristics (such as the dimension length of dynamic axes and the product of reduction dimensions). Each group uses a "representative shape" to perform a single autotune benchmark and select the optimal config. At runtime, the tuning result of the group is reused directly according to the group that the actual shape belongs to, achieving "tune once, reuse for multiple shapes". Compared with autotuning each shape separately, it significantly reduces the repeated compilation and tuning overhead in dynamic shape scenarios.

### Basic Principle

- **Grouping**: Inductor-Ascend extracts grouping features from the kernel (such as the dimension length of dynamic axes and the reduction product), constructs bucket boundaries for each feature, and divides the possible shape ranges into several groups.
- **Representative shape**: For each group, a representative shape is selected within its boundaries to generate the grid and tiling parameters of the group and run the benchmark.
- **Grouped autotune**: Using the representative shape as input, a single autotune benchmark is performed for each group to select the optimal candidate config and launcher.
- **Runtime dispatch**: Each time the kernel runs, feature values are extracted from the actual numel parameter, mapped to the corresponding group (group_id) through bucketize, the pre-tuned best launcher of the group is reused directly, and the runtime block (such as `R0BLOCK_SUB`) is instantiated according to the policy to complete the launch.

### Applicable Scenarios

- Scenarios that use `torch.compile(..., dynamic=None)` symbolic compilation and contain pointwise, reduction, or persistent_reduction Triton kernels in the graph.
- Scenarios where dynamic shape axes (such as BatchSize and SequenceLength) change at runtime and you want to reduce the repeated compilation and autotune overhead.
- Scenarios that support grouped scheduling and kernel persistence reuse in AOT (cpp wrapper) scenarios.

### Environment Variable Control

- `INDUCTOR_ASCEND_SYMBOLIC_GROUP_AUTOTUNE`: the master switch for grouped autotune.
- `INDUCTOR_ASCEND_SYMBOLIC_GROUP_TEMPLATES`: controls which template types of kernels participate in grouped autotune.

### Usage Constraints and Automatic Fallback

- It applies only to Triton kernels with dynamic shape axes; the behavior of static shape kernels is unaffected.
- It applies only to the three template kernel types `pointwise`, `reduction`, and `persistent_reduction`. The template types that participate in tuning can be controlled through `INDUCTOR_ASCEND_SYMBOLIC_GROUP_TEMPLATES`.
- It is currently a grayscale switch. When the grouping plan is not supported (for example, inconsistent kernel access signatures or the inability to construct a group representative) or the memory usage of the grouped benchmark exceeds the budget, it automatically falls back to the normal autotune process.

For detailed descriptions of each environment variable, refer to:

- **[INDUCTOR_ASCEND_SYMBOLIC_GROUP_AUTOTUNE](./INDUCTOR_ASCEND_SYMBOLIC_GROUP_AUTOTUNE.md)**
- **[INDUCTOR_ASCEND_SYMBOLIC_GROUP_TEMPLATES](./INDUCTOR_ASCEND_SYMBOLIC_GROUP_TEMPLATES.md)**

## Comparison with ShapeHandling

### Design Philosophy

| Feature | Design Philosophy | Core Method |
|------|----------|----------|
| **Symbolic** | Symbolic abstraction | Uses symbolic variables to represent unknown dimensions and maintains compilation flexibility |
| **ShapeHandling** | Tiered processing | Maps dynamic shapes to fixed tiers to reduce compilation overhead |

### Usage Scenarios

- **Symbolic applicable scenarios**:
  - Input shapes are completely dynamic and all possible values cannot be predicted.
  - Real runtime shape changes must be supported.
  - Maximum reusability of compilation results is desired.

- **ShapeHandling applicable scenarios**:
  - Input shapes change within a certain range.
  - Padding/splitting operations are acceptable.
  - Reduced compilation counts and improved inference efficiency are desired.

### Comparison of Compilation Result Reuse

```python
import torch
import torch_npu

# Define the model
def model_fn(A, B):
    return torch.matmul(A, B)

# Test different compilation modes
test_shapes = [(16, 32), (32, 32), (64, 32), (128, 32), (256, 32)]

# Static compilation (dynamic=False)
static_compiled = torch.compile(model_fn, backend='inductor', dynamic=False)

# Symbolic compilation (dynamic=True)
symbolic_compiled = torch.compile(model_fn, backend='inductor', dynamic=True)

# Automatic mode (dynamic=None)
auto_compiled = torch.compile(model_fn, backend='inductor', dynamic=None)

# shape_handling compilation
shape_options = {
    "enable_shape_handling": True,
    "shape_handling_configs": [{
        "type": "BATCHSIZE",
        "dimensions": 0,
        "min_size": 1,
        "max_size": 256,
        "policy": "TIMES"
    }]
}
shape_compiled = torch.compile(model_fn, backend='inductor', dynamic=False, options=shape_options)

# Run the test
print("*Test the reuse of inputs with different shapes:*")
print(f"Static (dynamic=False): *each shape requires a separate compilation*")
print(f"Symbolic (dynamic=True): *uses symbolic variables and may reuse the compilation result when shapes change*")
print(f"Auto (dynamic=None): *the framework automatically selects the optimal strategy*")
print(f"ShapeHandling: *maps shapes to tiers and reuses the compilation result for the same tier*")
```

## Best Practices

### 1. Select an Appropriate Compilation Mode

```python
import torch
import torch_npu

def model(A, B):
    return torch.matmul(A, B)

# Scenario 1: shapes are completely fixed
model_fixed = torch.compile(model, backend='inductor', dynamic=False)

# Scenario 2: shapes change dynamically but the range is controllable
model_dynamic_controlled = torch.compile(
    model, 
    backend='inductor', 
    dynamic=True,
    options = {
        "enable_shape_handling": True,
        "shape_handling_configs": [{
        "type": "BATCHSIZE",
        "dimensions": 0,
        "min_size": 1,
        "max_size": 256,
        "policy": "TIMES"
        }]
    }
)

# Scenario 3: shapes are completely dynamic and cannot be predicted
model_dynamic_full = torch.compile(model, backend='inductor', dynamic=True)

# Scenario 4: the shape change pattern is uncertain and you want the framework to handle it automatically
model_auto = torch.compile(model, backend='inductor', dynamic=None)
```

### 2. Use Dynamic Shape Grouped Autotune

In the dynamic shape (`dynamic=True`) compilation scenario, if the graph contains many pointwise or reduction Triton kernels that change with dynamic axes such as BatchSize and SequenceLength, you can enable grouped autotune to perform a single tuning with a representative shape and reuse it for multiple shapes in the same group, which reduces the repeated compilation and tuning overhead.

```bash
# Enable dynamic shape grouped autotune (disabled by default)
export INDUCTOR_ASCEND_SYMBOLIC_GROUP_AUTOTUNE=1

# Optional: limit the template types that participate in grouping (default: pointwise,reduction,persistent_reduction)
# export INDUCTOR_ASCEND_SYMBOLIC_GROUP_TEMPLATES=pointwise,reduction
```

```python
import torch
import torch_npu

def model_fn(x):
    return torch.nn.functional.relu(x).sum(dim=-1)

# Dynamic shape compilation, BatchSize changes at runtime
compiled_fn = torch.compile(model_fn, backend='inductor', dynamic=True)

# Under different BatchSize values, grouped autotune assigns groups automatically by shape and reuses the tuned config within a group.
# Shapes in the same group do not require repeated compilation and autotune.
for bs in (16, 17, 32, 33, 64):
    x = torch.randn(bs, 128, device="npu")
    out = compiled_fn(x)
```

**Recommendation**: When many similar shapes appear within the dynamic shape change range, enabling grouped autotune provides the greatest benefit. When the grouping plan is not supported or the memory usage of the grouped benchmark exceeds the budget, the framework automatically falls back to the normal autotune process.

### 3. Debug Symbolic Issues

```python
import torch
import torch_npu

# 1. Define a simple model function
def model_fn(A, B):
    return torch.matmul(A, B)

# 2. Prepare test data on NPU
A = torch.randn((16, 128), device="npu")
B = torch.randn((128, 16), device="npu")

# 3. Example 1: compile and run with torch.compile
compiled_fn = torch.compile(model_fn, backend='inductor', dynamic=True)
out = compiled_fn(A, B)
print("1. torch.compile *ran successfully, output shape:*", out.shape)

# 4. Example 2: export the computation graph with torch._dynamo.export and print it
graph_module, _ = torch._dynamo.export(model_fn)(A, B)
print("\n2. torch._dynamo.export *exported successfully, the generated graph code is:*")
print(graph_module.code)
```

## Precautions

1. **Performance trade-off**: Symbolic compilation improves flexibility but may introduce a certain runtime overhead.

2. **Compatibility issues**: Some complex models may encounter problems during symbolic compilation, so it is recommended that you perform thorough testing.

3. **Mode selection**: It is recommended that you use the `dynamic=None` automatic mode in the development stage and select an appropriate fixed mode in production based on actual shape characteristics.

4. **Mixed use**: Use different compilation modes together based on the characteristics of different model modules.

## Applicable Scenarios

- **Large language model inference**: Scenarios where BatchSize and SequenceLength change frequently.
- **Real-time inference systems**: Online services that must process inputs of different sizes.
- **Multimodal models**: Processing images and text of different resolutions or lengths.
- **Dynamic batching**: Systems where the batch size is adjusted dynamically based on load.
- **General inference services**: The range of input shape changes is uncertain and you want the framework to handle it automatically.

## Summary

The Symbolic feature provides the PyTorch Ascend extension with powerful dynamic shape processing capabilities. Through symbolic variable technology, developers can achieve efficient dynamic shape processing while keeping the code concise. It is recommended that you select an appropriate compilation mode based on the specific application scenario:

- `dynamic=False`: scenarios with completely fixed shapes.
- `dynamic=True`: scenarios where shapes change dynamically and cannot be predicted.
- `dynamic=None`: general scenarios where the shape change pattern is uncertain and you want the framework to handle it automatically.
