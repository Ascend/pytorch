# shapeHandling Feature Introduction

## Feature Overview

ShapeHandling is a feature in the PyTorch Ascend extension (a PyTorch adaptation layer for Huawei Ascend accelerator cards). It optimizes model compilation and execution performance under dynamic-shape inputs. It reduces the number of compilations by performing bucketing on the shapes of input tensors, reduces the number of graph captures in scenarios combined with aclgraph, and improves model inference efficiency.

Main functions include:

- Performs bucketing on the batch size and sequence length dimensions of tensors.
- Automatic padding and splitting operations.
- Supports custom bucketing strategies.
- Integrates with PyTorch Dynamo to provide compilation optimization.
- Reduces the number of compilations caused by input shape changes.
- Reduces the number of graph captures caused by input shape changes.

## How to Use

### Basic Usage

Enable the shape_handling feature through the `options` parameter of `torch.compile`:

```python
import torch
import torch_npu

# Define the model
def model_fn(A, B):
    return A + B

# Configure shape_handling
shape_options = {
    "enable_shape_handling": True,
    "shape_handling_configs": [
        {
            "type": "BATCHSIZE",
            "dimensions": 0,
            "value": 0.0,
            "min_size": 1,
            "max_size": 1024,
            "policy": "TIMES",
        },
        {
            "type": "SEQLEN",
            "dimensions": [1],
            "value": 0.0,
            "min_size": 1,
            "max_size": 1024,
            "policy": "TIMES",
        }
    ]
}

# Compile the model
compiled_fn = torch.compile(
    model_fn, 
    backend='inductor', 
    dynamic=False,
    options=shape_options
)

# Use the compiled model
A = torch.randn(32, 128, device="npu")
B = torch.randn(32, 128, device="npu")
out = compiled_fn(A, B)
```

## Configuration Parameter Description

### New fields in `torch.compile(..., options=...)`

| Field | Type | Required | Default Value | Description |
|---|---|---|---|---|
| `enable_shape_handling` | `bool` | Required when enabled | `False` | Whether to enable shape handling. |
| `shape_handling_configs` | `list[dict]` | Required when enabled | `None` | The list of shape rules. Supports at most two dimension types (`BATCHSIZE`, `SEQLEN`). |
| `shape_handling_dict` | `dict` | No | `None` | A collection of custom preprocessing/postprocessing functions. |

#### `shape_handling_configs`

| Field | Type | Required | Default Value | Description |
|---|---|---|---|---|
| `type` | `str` | Yes | None | The dimension type: `BATCHSIZE` or `SEQLEN`. |
| `dimensions` | `int` or `list[int]` | No | `BATCHSIZE->[0]`, `SEQLEN` derived by rule | The target dimension index. `SEQLEN` supports specifying it separately for each Tensor. |
| `indices` | `list[int]` | No | `[]` | Which input Tensors to apply to. An empty list means the processable Tensors are derived automatically at runtime. |
| `value` | `int`/`float` | No | `0.0` | The pad fill value. |
| `gears` | `list[int]` | No | `[]` | Explicitly specifies the gears. When not empty, it takes priority over `min_size/max_size/policy`. |
| `min_size` | `int` | No | `1` | The minimum value when generating gears automatically. |
| `max_size` | `int` | No | `1024` | The maximum value when generating gears automatically. |
| `policy` | `str` | No | `TIMES` | The gear generation strategy. Currently the `min/max` path only supports `TIMES`. |

#### `shape_handling_dict`

| Field | Recommended Signature | Description |
|---|---|---|
| `trans_pre_fn` | `(*args, **kwargs) -> list[torch.Tensor]` | Before transform, converts the call inputs into a Tensor list. |
| `trans_post_fn` | `(list[list[torch.Tensor]]) -> tuple[list[tuple], list[dict]]` | After transform, restores the grouped Tensors into multiple groups of args/kwargs. |
| `re_pre_fn` | `(list[Any]) -> list[list[torch.Tensor]]` | Before recover, converts multiple groups of results back into Tensor groups. |
| `re_post_fn` | `(list[torch.Tensor]) -> Any` | After recover, restores the final return structure. |

### Dimension Type Description

- **BATCHSIZE**: The batch dimension. All affected tensors must share the same batch dimension.
- **SEQLEN**: The sequence length dimension. Different sequence dimension positions can be specified for different tensors.

### Gear Generation Strategy

- **TIMES**: Generates integer powers of 2 as gears based on min_size and max_size.
- **CUSTOM**: Uses custom gears (specified through the gears parameter).

## Comparison Before and After Enabling the Feature

### Before Enabling

When shape_handling is not used, inputs with different shapes trigger multiple compilations:

```python
import torch
import torch_npu

compiled_fn = torch.compile(model_fn, backend='inductor', dynamic=False)

# Running different shapes triggers multiple compilations
test_shapes = [(3, 20), (4, 20), (5, 20), (6, 20)]
for shape in test_shapes:
    A = torch.randn(shape, device="npu")
    B = torch.randn(shape, device="npu")
    out = compiled_fn(A, B)

# Number of compilations: 4
```

### After Enabling

When shape_handling is used, inputs in the same gear share the compilation result:

```python
import torch
import torch_npu

compiled_fn = torch.compile(model_fn, backend='inductor', dynamic=False, options=shape_options)

# Running different shapes triggers only 2 compilations
test_shapes = [(3, 20), (4, 20), (5, 20), (6, 20)]
for shape in test_shapes:
    A = torch.randn(shape, device="npu")
    B = torch.randn(shape, device="npu")
    out = compiled_fn(A, B)

# Number of compilations: 2
```

## Advanced Features

### Custom Preprocessing and Postprocessing Functions

#### The NPUShapeHandling Class

`NPUShapeHandling` is the core implementation class of shape handling. The Python-side wrapper is located in `torch_npu/utils/_dynamo.py`, the underlying implementation is provided by `torch_npu._C._NPUShapeHandling`, and it is exported through `torch_npu._inductor`:

```python
from torch_npu._inductor import NPUShapeHandling
# An equivalent access method: torch_npu._inductor.NPUShapeHandling
```

The constructor parameters are as follows:

| Parameter | Type | Required | Default Value | Description |
|---|---|---|---|---|
| `configs` | `list[dict]` | No | The default `BATCHSIZE` rule for processing dim 0 | The list of bucketing rules. The fields are exactly the same as `shape_handling_configs` (see Configuration Parameter Description). When empty, lazy initialization is used, and `indices` is derived from the actual inputs at the first `transform`. |
| `transform_pre_fn` | `Callable[..., list[torch.Tensor]]` | No | `None` | Preprocessing before transform. The input parameters are `(*args, **kwargs)`, and it must return the Tensor list that participates in bucketing. When not set, the input structure is flattened automatically and all Tensors in it are extracted. When this item is set, `transform_post_fn` must be provided at the same time. |
| `transform_post_fn` | `Callable[[list[list[torch.Tensor]]], tuple[list[tuple], list[dict]]]` | No | `None` | Postprocessing after transform. Restores each group of Tensors to a group of call parameters and returns `(args_list, kwargs_list)`. When not set, it is restored automatically according to the original args/kwargs structure, but it is available only when `transform_pre_fn` is not set. |
| `recover_pre_fn` | `Callable[[list[Any]], list[list[torch.Tensor]]]` | No | `None` | Preprocessing before recover. Converts each group of execution results into the Tensor groups required by `recover`. When not set, the outputs of each group are flattened automatically. When this item is set, `recover_post_fn` must be provided at the same time. |
| `recover_post_fn` | `Callable[[list[torch.Tensor]], Any]` | No | `None` | Postprocessing after recover. Converts the cropped and concatenated Tensor list into the final return structure. When not set, it is restored automatically according to the original output structure, but it is available only when `recover_pre_fn` is not set. |

#### When Custom Functions Take Effect

The four functions are hooked onto the bucketing (transform) and recovery (recover) processes respectively, and the execution order is as follows:

```text
transform_hook(*args, **kwargs):
  ① transform_pre_fn(*args, **kwargs)      -> list[Tensor]
  ② transform(tensors)                     -> list[list[Tensor]]   # Fills by gear; when processing the batch dimension, splits into shards if the maximum gear is exceeded
  ③ transform_post_fn(trans_outputs)       -> (args_list, kwargs_list)

recover_hook(groups):
  ① recover_pre_fn(groups)                 -> list[list[Tensor]]
  ② recover(tensor_groups)                 -> list[Tensor]         # Removes padding and concatenates shards
  ③ recover_post_fn(re_outputs)            -> *final return structure*
```

> When you set custom preprocessing, you must provide the corresponding postprocessing at the same time. When you only customize postprocessing, the preprocessing uses the default logic.
>
> Naming correspondence: When used through `torch.compile`, the four functions are placed in `shape_handling_dict` with the key names `trans_pre_fn`, `trans_post_fn`, `re_pre_fn`, and `re_post_fn`. When `NPUShapeHandling` is constructed directly, the parameter names are `transform_pre_fn`, `transform_post_fn`, `recover_pre_fn`, and `recover_post_fn`. The two sets of names correspond to each other one by one.

#### Example 1: Using NPUShapeHandling Directly

Custom functions are used when the inputs or outputs are not standard Tensor containers. The following example does not set custom functions. It directly instantiates `NPUShapeHandling` and uses the default hooks to manually call `transform_hook` / `recover_hook` to complete a full bucketing execution process:

```python
import torch
import torch_npu
from torch_npu._inductor import NPUShapeHandling

# Bucketing rule: bucketing by the batch dimension (dim 0), with the gears [4, 8]
configs = [
    {
        "type": "BATCHSIZE",
        "dimensions": [0],
        "indices": [],      # Automatically derives the Tensors that can be bucketed; Tensors without the corresponding dimension are skipped
        "value": 0.0,       # The padding fill value
        "gears": [4, 8],    # Explicitly specifies the gears
    }
]

handler = NPUShapeHandling(configs=configs)

def model_fn(a, b):
    return a + b

a = torch.randn(3, 20, device="npu")
b = torch.randn(3, 20, device="npu")

# ① Bucketing: rounds up to the smallest gear that is not smaller than the input (3 -> 4), and restores it into per-group args/kwargs
new_args, new_kwargs = handler.transform_hook(a, b)

# ② Executes the model function directly group by group (this example does not use torch.compile)
outputs = [model_fn(*args, **kwargs) for args, kwargs in zip(new_args, new_kwargs)]

# ③ Recovery: removes padding and restores the original shape
out = handler.recover_hook(outputs)
print(out.shape)  # torch.Size([3, 20])
```

#### Example 2: Injecting Custom Functions through torch.compile

If the model input parameters contain non-Tensor parameters or custom structures that automatic flattening cannot cover, inject custom functions through `shape_handling_dict`. The following example fixes the scaling factor as `SCALE`, which is passed to each group by `trans_post_fn`:

```python
import torch
import torch_npu

configs = [
    {
        "type": "BATCHSIZE",
        "dimensions": [0],
        "indices": [],
        "value": 0.0,
        "gears": [4, 8],
    }
]

SCALE = 2.0

def model_fn(tensors, scale):
    return [t * scale for t in tensors]

# Before transform: passes only the Tensor list to the bucketing logic
def trans_pre_fn(tensors, scale):
    return list(tensors)

# After transform: reassembles the positional parameters and keyword parameters of each group
def trans_post_fn(trans_outputs):
    new_args = [([*group],) for group in trans_outputs]
    new_kwargs = [{"scale": SCALE} for _ in trans_outputs]
    return new_args, new_kwargs

# Before recover: converts the execution results of each group back into Tensor groups
def re_pre_fn(outputs):
    return [list(out) for out in outputs]

# After recover: organizes into the final return structure
def re_post_fn(re_outputs):
    return list(re_outputs)

shape_options = {
    "enable_shape_handling": True,
    "shape_handling_configs": configs,
    "shape_handling_dict": {
        "trans_pre_fn": trans_pre_fn,
        "trans_post_fn": trans_post_fn,
        "re_pre_fn": re_pre_fn,
        "re_post_fn": re_post_fn,
    },
}

compiled_fn = torch.compile(
    model_fn,
    backend="inductor",
    dynamic=False,
    options=shape_options,
)

for batch in (3, 5):
    tensors = [torch.randn(batch, 16, device="npu") for _ in range(2)]
    out = compiled_fn(tensors, SCALE)
    print(batch, [t.shape for t in out])  # 3 [torch.Size([3, 16]), ...]; 5 [torch.Size([5, 16]), ...]
```

## Precautions

1. ShapeHandling currently supports processing at most two dimensions (BATCHSIZE and SEQLEN).
2. For the BATCHSIZE type, only the first element in the dimensions list is used.
3. For the SEQLEN type, if a single dimension value is provided, it is automatically applied to all affected tensors.
4. When the batch dimension (`BATCHSIZE`) exceeds the maximum gear, it is automatically split into shards; when the sequence dimension (`SEQLEN`) exceeds the maximum gear, an error is reported. When `gears` is explicitly set, the maximum value among them is used; otherwise `max_size` is used.
5. When the dimension to be processed does not match a gear and a larger gear exists, it is padded to the smallest such gear.

## Performance Benefits

- **Fewer compilations**: Inputs in the same gear share the compilation result, avoiding repeated compilation.
- **Higher inference efficiency**: Bucketing optimizes the utilization of computing resources.
- **Dynamic-shape support**: Efficient execution is maintained even when input shapes change.
- **Flexible configuration**: Custom gears and processing strategies are supported to adapt to different scenario requirements.

## Applicable Scenarios

- Scenarios where input shapes change frequently during model inference.
- Scenarios where the batch size is not fixed.
- Scenarios where the sequence length varies significantly.
- Scenarios with high requirements for compilation time and inference performance.

## Example: Comparison of Different Compilation Modes

| Compilation Mode | Number of Compilations (4 different-shape inputs, sharing two gears) | Characteristics |
|---------|---------------------------|------|
| Static shape (dynamic=False) | 4 | Each shape requires compilation |
| Static shape + shape_handling | 2 | Same gear shares the compilation result |
| aclgraph used alone | 4 | Each shape requires recapturing aclgraph |
| aclgraph + shape_handling | 2 | Same gear shares aclgraph |

## Combining with aclgraph (NPUGraph)

### aclgraph Overview

aclgraph (NPUGraph) is a hardware-level offloading optimization technology. It captures a series of NPU operations into a static graph that is cached on the NPU device, so that one capture can be replayed many times and the overhead of repeated Kernel launches is avoided. It is enabled through `torch.compile(backend="npugraphs")` and suits scenarios with fixed input shapes.

### Benefits of Combined Use

When shape_handling is combined with aclgraph, the following benefits are obtained:

1. **Extends the applicable scenarios of aclgraph**: aclgraph originally requires the input shapes to be completely fixed, while shape_handling can map different but similar shapes to the same gear, enabling aclgraph to process more input shapes.

2. **Fewer aclgraph captures**: Through bucketing, inputs in the same gear can share the same aclgraph, reducing the overhead of repeated captures.

3. **Retains the performance advantage of aclgraph**: Within each gear, aclgraph still delivers the performance advantage of capturing once and replaying many times.

### Usage Example

```python
import torch
import torch_npu

# Define the model
def model_fn(A, B):
    return A + B

# Configure shape_handling
shape_options = {
    "enable_shape_handling": True,
    "shape_handling_configs": [
        {
            "type": "BATCHSIZE",
            "dimensions": 0,
            "min_size": 1,
            "max_size": 1024,
            "policy": "TIMES",
        }
    ]
}

# Compile the model using the aclgraph backend
compiled_fn = torch.compile(
    model_fn, 
    backend='npugraphs',  # Use the aclgraph backend
    options=shape_options
)

# Run inputs with different shapes; inputs in the same gear share aclgraph
test_shapes = [(3, 20), (4, 20), (5, 20), (6, 20)]
for shape in test_shapes:
    A = torch.randn(shape, device="npu")
    B = torch.randn(shape, device="npu")
    out = compiled_fn(A, B)
    print(f"Input shape: {shape}, Output shape: {out.shape}")
```

### Comparison Cases

#### Without shape_handling

```python
# Without shape_handling
compiled_fn = torch.compile(model_fn, backend='npugraphs')

# Run inputs with different shapes; each shape triggers a new aclgraph capture
test_shapes = [(3, 20), (4, 20), (5, 20), (6, 20)]
for shape in test_shapes:
    A = torch.randn(shape, device="npu")
    B = torch.randn(shape, device="npu")
    out = compiled_fn(A, B)  # aclgraph is recaptured each time

# Number of captures: 4
```

#### With shape_handling

```python
# With shape_handling
compiled_fn = torch.compile(model_fn, backend='npugraphs', options=shape_options)

# Run inputs with different shapes; inputs in the same gear share aclgraph
test_shapes = [(3, 20), (4, 20), (5, 20), (6, 20)]
for shape in test_shapes:
    A = torch.randn(shape, device="npu")
    B = torch.randn(shape, device="npu")
    out = compiled_fn(A, B)  # Inputs in the same gear share aclgraph

# Number of captures: 2 (gear configuration is the same as the previous case)
```

### Performance Comparison

| Configuration | Number of Captures (4 different-shape inputs) | First Execution Time | Subsequent Execution Time | Applicable Scenarios |
|------|---------------------------|-------------|-------------|----------|
| aclgraph used alone | 4 | Slower (captures each time) | Fast (replay) | Scenarios with fixed input shapes |
| aclgraph + shape_handling | 2 | Slower (captures only the first time) | Fast (replay) | Scenarios where input shapes change within a certain range |

### Precautions

1. When the aclgraph backend is used, shape_handling processes the inputs before capturing aclgraph to ensure that inputs in the same gear have the same shape.

2. For the aclgraph backend, it is recommended that you set the `dynamic` parameter to `False`, because aclgraph itself does not support dynamic shapes.

3. When used together, configure the gears of shape_handling reasonably to ensure that shape changes within the same gear do not affect the correctness of the model.

## Summary

ShapeHandling is a powerful feature that can significantly reduce the number of compilations under dynamic-shape inputs and improve model inference efficiency. By configuring the bucketing strategy reasonably, you can achieve better performance while maintaining model correctness.

In particular, when combined with aclgraph (NPUGraph), shape_handling can extend the applicable scenarios of aclgraph so that it can process more input shapes while retaining the performance advantage of aclgraph. This is especially useful for scenarios where input shapes change within a certain range.
