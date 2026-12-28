# TORCHINDUCTOR_ENABLE_GRAD_MATMUL_TRANSPOSE_OPT

## Feature Description

TORCHINDUCTOR_ENABLE_GRAD_MATMUL_TRANSPOSE_OPT=1

Controls the switch of grad_matmul_transpose_opt_pass. This pass makes the weight gradient directly produced in a contiguous layout, and rewrites permute(mm(lhs, rhs), [1, 0]) on the backward output to mm(rhs.T, lhs.T), avoiding another transpose-and-move operation on the mm result.

```text
# Before rewrite
permute(mm(lhs, rhs), [1, 0])

# After rewrite
mm(rhs.T, lhs.T)
```

1. The environment variable is not set by default, which is equivalent to disabling it. In this case, the pass is not registered, and neither the inference nor the training path executes it.
2. When the value is 1, true, yes, on, or y (case-insensitive), the pass is enabled. Other values are treated as disabling it.
3. The pass is registered in the POST stage (pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1).
4. After enabling, the pass can still be disabled through SHUT_DOWN_FX_PASS_LIST. The two switches are combined as a union.

## Configuration Samples

To observe the following logs, enable the inductor DEBUG log at the same time:

```bash
export INDUCTOR_ASCEND_LOG_LEVEL=DEBUG
```

### Enabling grad_matmul_transpose_opt_pass

```bash
export TORCHINDUCTOR_ENABLE_GRAD_MATMUL_TRANSPOSE_OPT=1
```

```output
# Verification: observe that grad_matmul_transpose_opt_pass is registered in the log
DEBUG - Registering function grad_matmul_transpose_opt_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
```

### Keeping It Disabled (Default)

```bash
unset TORCHINDUCTOR_ENABLE_GRAD_MATMUL_TRANSPOSE_OPT
```

```output
# Verification: observe that grad_matmul_transpose_opt_pass is not registered in the log
DEBUG - Ignoring registration of grad_matmul_transpose_opt_pass
```

## Usage Constraints

- Only rewrites the permute(mm(...), [1, 0]) that directly serves as the output in the backward graph. This pass targets the training scenario.
- The current version takes effect only for square matrix outputs. In this way, M/N/K remain unchanged, and the performance risk introduced by changing the GEMM operands is limited to a controllable range.

## Supported Models

<term>Ascend 950DT products</term>
