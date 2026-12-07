# INDUCTOR\_ASCEND\_LOG\_LEVEL

## 功能描述

通过此环境变量可配置Inductor模块的日志级别，控制日志输出的详细程度。

- 默认值为`WARNING`：输出警告信息。
- 配置为`DEBUG`：输出最详细的调试信息。
- 配置为`INFO`：输出一般信息。
- 配置为`ERROR`：输出错误信息。
- 配置为`CRITICAL`：输出严重错误信息。

> [!NOTE]
>
> 该环境变量在`torch_npu._inductor`模块初始化时读取并缓存，运行中修改不会生效。

PyTorch通过`torch._inductor.config.log_level`配置日志级别，TorchNPU通过此环境变量提供相关配置。

## 配置示例

以下设置将Ascend Inductor的日志级别设为`DEBUG`。

```bash
export INDUCTOR_ASCEND_LOG_LEVEL=DEBUG
```

## 使用约束

无

## 支持的型号

<!-- npu="910" id1 -->
- <term>Atlas训练系列产品</term>
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950DT系列产品</term>
<!-- end id2 -->
