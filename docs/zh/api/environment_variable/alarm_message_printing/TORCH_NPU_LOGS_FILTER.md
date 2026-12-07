# TORCH\_NPU\_LOGS\_FILTER

## 功能描述

此环境变量用于过滤TorchNPU日志输出内容，通过允许列表和阻止列表机制筛选需要显示的日志信息，帮助开发者在大量日志中快速定位关键信息。

配合`TORCH_NPU_LOGS`使用时，可以在开启日志打印的基础上，进一步精细化控制日志输出内容，减少无关日志干扰，提升调试效率。

允许列表和阻止列表机制说明：

- 允许列表（+前缀）：仅显示匹配指定关键字的日志信息。
- 阻止列表（-前缀）：过滤掉匹配指定关键字的日志信息。

此环境变量默认未配置。

## 配置示例

以下示例使用OpPlugin模块演示过滤功能，该功能同样适用于其他模块（memory、dispatch等）。

- 允许列表过滤：

    ```bash
    export TORCH_NPU_LOGS="+op_plugin"
    export TORCH_NPU_LOGS_FILTER="+aclnnAdd,+aclnnMul"
    ```

    以上配置表示开启OpPlugin模块的DEBUG级别日志，并仅显示包含"aclnnAdd"或"aclnnMul"算子的日志信息。

- 阻止列表过滤：

    ```bash
    export TORCH_NPU_LOGS="+op_plugin"
    export TORCH_NPU_LOGS_FILTER="-aclnnAdd,-aclnnMul"
    ```

    以上配置表示开启OpPlugin模块的DEBUG级别日志，并过滤掉包含"aclnnAdd"或"aclnnMul"算子的日志信息。

- 关闭过滤：

    ```bash
    unset TORCH_NPU_LOGS_FILTER
    ```

## 使用约束

- 过滤规则区分大小写。
- 允许列表和阻止列表可以混合使用，阻止列表优先级高于允许列表。
- 关键字匹配采用子串匹配方式，即日志内容包含指定关键字即视为匹配。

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
