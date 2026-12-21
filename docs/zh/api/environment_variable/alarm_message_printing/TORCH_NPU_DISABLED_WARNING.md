# TORCH\_NPU\_DISABLED\_WARNING

> [!CAUTION]
>
> 该环境变量已废弃，建议使用[TORCH\_NPU\_WARNING\_DISABLE](TORCH_NPU_WARNING_DISABLE.md)替代。两者同时配置时，优先读取新环境变量。

## 功能描述

通过此环境变量可配置是否打印TorchNPU的告警信息。

- 未设置`TORCH_NPU_WARNING_DISABLE`，且本变量未配置或值不为1时，仅全局rank 0的进程打印此类告警。未设置`RANK`时也会打印。
- 配置值为1时，关闭此开关控制的TorchNPU告警。若同时设置了`TORCH_NPU_WARNING_DISABLE`，以该变量为准。

此环境变量默认未配置。

> [!CAUTION]
>
> 关闭告警信息打印，仅针对TorchNPU的告警信息，不会影响原生PyTorch、第三方库或用户脚本中的告警。

## 配置示例

关闭告警信息打印：

```bash
export TORCH_NPU_DISABLED_WARNING=1
```

重新开启告警信息打印：

```bash
unset TORCH_NPU_DISABLED_WARNING
```

## 使用约束

该环境变量仅在PyTorch 2.1.0及以上版本生效。

## 支持的型号

<!-- npu="910" id1 -->
- <term>Atlas训练系列产品</term>
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2训练系列产品</term>
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3训练系列产品</term>
<!-- end id3 -->
<!-- npu="910b" id6 -->
- <term>Atlas 800I A2推理服务器</term>
<!-- end id6 -->
<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>
<!-- end id4 -->
<!-- npu="950" id5 -->
- <term>Ascend 950DT系列产品</term>
<!-- end id5 -->
