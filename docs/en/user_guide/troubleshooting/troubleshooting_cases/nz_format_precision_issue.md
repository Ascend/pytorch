# Precision Issue After Using the NZ Format

## Symptom

During network tuning, after the user enables [`torch.npu.config.allow_internal_format = True`](https://gitcode.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu-npu/%EF%BC%88beta%EF%BC%89torch_npu-npu-config-allow_internal_format.md), the model computation results show precision anomalies.

## Cause Analysis

The Ascend NPU internally supports two tensor data layout formats: ND (N-Dimensional) is the standard multi-dimensional layout format, which is consistent with the native PyTorch format and has good universality; NZ (Z-order) is a fractal layout format that reorganizes data into 16×16 blocks, which improves the memory access efficiency of some operators and is commonly used in network tuning scenarios.

The user code contains tensor inputs in NZ format. When the `torch.npu.config.allow_internal_format` switch is disabled (default value `False`), TorchNPU implicitly converts the NZ format to the ND format before computation, which is transparent to users.

After the `torch.npu.config.allow_internal_format` switch is enabled, TorchNPU no longer performs implicit format conversion, and tensors in NZ format directly participate in operator computation. Because the computation paths of some operators in NZ format differ numerically from those in ND format, the final results show precision anomalies.

## Solution

Choose one of the following methods based on the actual scenario:

1. **Recommended**: Convert the input data in NZ format to the ND format before passing it to the model, for example:

   ```python
   input_tensor = input_tensor.float().npu_format_cast(2)  # 2 indicates the ND format
   ```

2. Keep the `torch.npu.config.allow_internal_format` switch disabled (keep the default value `False`).
