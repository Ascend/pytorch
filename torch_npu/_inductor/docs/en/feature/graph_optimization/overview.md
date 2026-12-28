# Graph Optimization Feature Introduction

This document introduces the graph optimization feature. It describes the composition and enablement of TorchNPU custom optimization passes based on PyTorch Inductor in the pre and post graph optimization stages. It also provides usage samples and a compilation log verification method. This document applies to users who need to improve model compilation and inference performance on Ascend AI processors.

## Graph Optimization Feature Overview

CANN (Huawei heterogeneous computing architecture) supports multiple AI frameworks. The architecture is based on open-source PyTorch and adapts to Ascend AI processors through TorchNPU. TorchNPU uses the Inductor compiler capability in PyTorch to accelerate model compilation. Because open-source PyTorch has weak Ascend adaptability and insufficient graph optimization capability for different models, custom optimization passes (optimization steps) are required to enhance graph optimization capability and further improve model performance.

![Inductor graph optimization stages and custom pass insertion points](image.svg)

Currently, the passes are mainly applied in the model inference process, in the pre and post graph optimization stages. The included passes are as follows:

```text
# pre
cat_slice_cat_fold_pass
pad_slice_fold
dtype_optimal_pass
fusion_attention_v3_pass
```

```text
# post
fold_four_op_pass
fold_cast
fold_cat
fold_clone
fold_expand
fold_detach
fold_reduce
fold_sink_view
fold_slice
fold_squeeze
fold_to_copy
view_fold_pass
fold_where
fold_redundant_ops
cat_to_view_pass
repeat_to_expand_pass
fold_iota_arithmetic_pass
broadcast_const_mask_compress
masked_add_compose_pass
bool_cast_mul_to_where_pass
sign_diff_hamming_fuse_pass
batch_embedding_fusion_pass
stack_sum_to_add_chain_pass
multi_slice_concat_pass         (*registered by default when the SoC version is Ascend950 or higher*)
grouped_matmul_fusion_pass      (*registered by default when the SoC version is Ascend950 or higher*)
```

You can disable custom passes by name through [SHUT_DOWN_FX_PASS_LIST](./SHUT_DOWN_FX_PASS_LIST.md).

The following passes are disabled by default and are not registered. They must be enabled explicitly through the corresponding environment variables.

```text
# post (disabled by default; the enable switch is in parentheses)
fused_matmul_relu_pass          (TORCHINDUCTOR_ENABLE_FUSED_MATMUL_RELU)
grad_matmul_transpose_opt_pass  (TORCHINDUCTOR_ENABLE_GRAD_MATMUL_TRANSPOSE_OPT)
```

For the values, verification methods, and usage constraints of each switch, refer to **[TORCHINDUCTOR_ENABLE_FUSED_MATMUL_RELU](./TORCHINDUCTOR_ENABLE_FUSED_MATMUL_RELU.md)** and **[TORCHINDUCTOR_ENABLE_GRAD_MATMUL_TRANSPOSE_OPT](./TORCHINDUCTOR_ENABLE_GRAD_MATMUL_TRANSPOSE_OPT.md)**.

The rewrites of the four added passes above also hold on the training graph. Therefore, they are not limited to inference only, and both the inference and training paths execute them.

## Graph Optimization Feature Usage Sample

**Prerequisites**:

- The `torch_npu` package is installed on the system (the corresponding version must match the PyTorch version in use).
- The machine is equipped with an Ascend NPU, and the driver and runtime environment are correctly installed.
- Confirm that the PyTorch version is >= 2.0 to support `torch.compile`.

```python
import torch
from torch._dynamo.testing import rand_strided
import torch_npu


def op_calc(t1):
    inputPad = torch._C._nn.pad(t1, [0, 0, 0, 50], "constant", 0.0)
    inputSlice = inputPad[:50, :]
    output = torch.relu(inputSlice)
    return output


shapeA, strideA = (50, 100), (100, 1)
a = rand_strided(shapeA, strideA, device="npu", dtype=torch.float32)
with torch.no_grad():
    optimized = torch.compile(
        op_calc, backend="inductor", dynamic=False
    )  # Use PyTorch compilation mode, select backend="inductor", and enable the graph optimization pass by default at compile time
    compile_result = optimized(a)  # Get the running result
```

## Graph Optimization Feature Application Effect

### During Compilation

During compilation, set the inductor log level to DEBUG (export INDUCTOR_ASCEND_LOG_LEVEL=DEBUG). The following output indicates that the pass takes effect:

```python
# Set the inductor log level to observe the pass taking effect
import os
os.environ["INDUCTOR_ASCEND_LOG_LEVEL"] = "DEBUG"
import torch
```

```output
# Log indicating that the compiler pass takes effect
DEBUG - Registering function cat_to_view_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function repeat_to_expand_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function fold_iota_arithmetic_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function broadcast_const_mask_compress from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function masked_add_compose_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function bool_cast_mul_to_where_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function sign_diff_hamming_fuse_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function batch_embedding_fusion_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function stack_sum_to_add_chain_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function cat_slice_cat_fold_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.PRE, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function pad_slice_fold from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.PRE, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function fold_four_op_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function fold_cast from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function fold_cat from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function fold_clone from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function fold_detach from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function fold_expand from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function fold_reduce from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function fold_sink_view from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function fold_slice from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function fold_squeeze from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function fold_to_copy from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function view_fold_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function fold_where from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function fold_redundant_ops from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
DEBUG - Registering function dtype_optimal_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.PRE, fx_pass_level=FxPassLevel.LEVEL1
```

### Running Result

The current graph optimization feature provides multiple graph optimization passes. Taking the pad_slice_fold pass as an example, the following code shows the graph before and after optimization:

```python
# Before optimization
def op_calc(self, t1):
    inputPad = torch._C._nn.pad(t1, [0, 0, 0, 50], "constant", 0.0)
    inputSlice = inputPad[:50, :]
    output = torch.relu(inputSlice)
    return output
```

```python
# After optimization
def op_calc(self, t1):
    inputSlice = t1[:50, :]
    output = torch.relu(inputSlice)
    return output
```
