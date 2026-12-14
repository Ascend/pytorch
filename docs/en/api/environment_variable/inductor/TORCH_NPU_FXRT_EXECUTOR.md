# TORCH\_NPU\_FXRT\_EXECUTOR

## Function Description

This environment variable specifies the executor of the FXRT graph runtime. This configuration applies to both entry points: Inductor's `options={"fxrt": True}` and `torch.compile(..., backend="fxrt")`. For details, see [FXRT](../../../user_guide/torch_compile/compilation_backend/fxrt.md).

- Not set, or set to `default`: Uses the FXRT default executor.
- Set to `GERT`: Uses the `GERT` executor, which requires CANN 9.3.0 or later.

> [!NOTE]
>
> The executor is read at each graph compilation. Set it before the compiled object is executed for the first time. The only valid values are `default` and `GERT`; other values cause an error.

This environment variable is provided by TorchNPU. PyTorch has no directly corresponding environment variable.

## Configuration Example

Use the default executor. You can skip setting this environment variable; when it is not set, the FXRT default executor is used:

```bash
# It can be left unset. When it is not set, the default runtime is used.
export TORCH_NPU_FXRT_EXECUTOR=default
```

Use the GERT executor:

```bash
export TORCH_NPU_FXRT_EXECUTOR=GERT
```

## Usage Constraints

- This variable takes effect only when FXRT is enabled. Inductor compilation requires `fxrt=True` to be set, or the `backend` of `torch.compile()` to be specified as `"fxrt"`.
- When it is set to `GERT`, CANN 9.3.0 or later is required. The only valid values are `default` and `GERT`; other values cause an error.

## Supported Products

<!-- npu="950" id1 -->
<term>Ascend 950DT products</term>
<!-- end id1 -->
