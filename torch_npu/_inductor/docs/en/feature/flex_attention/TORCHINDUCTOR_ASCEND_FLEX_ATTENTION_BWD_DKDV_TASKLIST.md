# TORCHINDUCTOR_ASCEND_FLEX_ATTENTION_BWD_DKDV_TASKLIST

## Feature Description

Controls whether the FlexAttention backward pre-generated mask path can use the task list to schedule dK/dV. The default value is 1.

| Value | Description |
| --- | --- |
| 1 | Allows the task list path to be used when the conditions are met. |
| 0 | Disables the task list path and retains the default dK/dV scheduling. |

## Configuration Example

```shell
export TORCHINDUCTOR_ASCEND_FLEX_ATTENTION_BWD_DKDV_TASKLIST=1
python flex_attention_example.py
```

For `flex_attention_example.py`, refer to [Quick Start](./overview.md).

## Usage Constraints

- Controls only the task list scheduling of dK/dV. It does not control the forward pass or dQ, and it does not change the autograd interface.
- Requires conditions such as the pre-generated mask path, static shapes, a supported mask layout, and int32 contiguous metadata. The current path also requires that the batch of both Query and Key/Value is 1, the head dimension of the mask is 1, and the FP32 accumulation and on-chip memory resource limits are satisfied.
- After it is enabled, the applicable conditions are still checked; when the conditions are not met, the default dK/dV path is used. Whether it is faster should be determined by the steady-state time of the actual input.
- Use a new process after setting the environment variable.

## Supported Models

- <term>Ascend 950PR&950DT products</term>
