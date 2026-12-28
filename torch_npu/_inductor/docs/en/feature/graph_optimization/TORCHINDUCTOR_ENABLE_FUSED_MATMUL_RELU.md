# TORCHINDUCTOR_ENABLE_FUSED_MATMUL_RELU

## Feature Description

TORCHINDUCTOR_ENABLE_FUSED_MATMUL_RELU=1

Controls the switch of fused_matmul_relu_pass. This pass fuses relu(addmm) into npu_fused_matmul (corresponding to aclnnFusedMatmul, fusedOpType="relu", that is, y = relu(x1@x2 + bias)). relu is no longer dispatched as an independent pointwise kernel, and the intermediate result no longer needs to be written back and moved out.

The covered graph patterns are as follows:

```text
Pattern1: relu(addmm(bias, x, w))       -> npu_fused_matmul(x, w, bias, "relu")
Pattern2: view(relu(view(addmm(...))))  -> view(npu_fused_matmul(...))
          *AOT decomposes a 3D linear into this pattern. relu acts on the view. relu is pointwise,*
          *so it is absorbed into the operator, and the output is still carried by the original view*
Pattern3: relu(mm(x, w) + bias)         -> npu_fused_matmul(x, w, bias, "relu")
          *the pattern that appears when inductor does not fold mm+add into addmm*
Pattern4: relu(mm(x, w))                -> npu_fused_matmul(x, w, "relu")
          *a linear/matmul without bias, the operator bias is optional and remains None*
```

1. The environment variable is not set by default, which is equivalent to disabling it. In this case, the pass is not registered, and neither the inference nor the training path executes it.
2. When the value is 1, true, yes, on, or y (case-insensitive), the pass is enabled. Other values are treated as disabling it.
3. The pass is registered in the POST stage (pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1): in the post_grad graph, linear is already decomposed, and the weight of addmm is already (K, N), which directly corresponds to x2 of the operator. No additional transpose or reshape needs to be inserted.
4. After enabling, the pass can still be disabled through SHUT_DOWN_FX_PASS_LIST. The two switches are combined as a union.

## Configuration Samples

To observe the following logs, enable the inductor DEBUG log at the same time:

```bash
export INDUCTOR_ASCEND_LOG_LEVEL=DEBUG
```

### Enabling fused_matmul_relu_pass

```bash
export TORCHINDUCTOR_ENABLE_FUSED_MATMUL_RELU=1
```

```output
# Verification: observe that fused_matmul_relu_pass is registered in the log
DEBUG - Registering function fused_matmul_relu_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
```

### Keeping It Disabled (Default)

```bash
unset TORCHINDUCTOR_ENABLE_FUSED_MATMUL_RELU
```

```output
# Verification: observe that fused_matmul_relu_pass is not registered in the log
DEBUG - Ignoring registration of fused_matmul_relu_pass
```

## Usage Constraints

The matching conditions of this pass are strict. If any of the following conditions is not met, the original graph remains unchanged:

- Only <term>Ascend 950DT products</term> provide the npu_fused_matmul operator.
- Both x1 and the weight must be 2D, and the rank of x2 must be the same as that of x1. Broadcasting is not supported.
- The dtype of all inputs must be the same and must be float16 or bfloat16.
- When a bias is present, the bias must be 1D and contiguous.
- The replaced node must be single-user.

## Supported Models

<term>Ascend 950DT products</term>
