# ACL\_OP\_COMPILER\_CACHE\_MODE

## 功能描述

通过此环境变量可配置算子编译磁盘缓存模式。

- 配置为`enable`：启用算子编译磁盘缓存。启用后可以避免针对相同编译参数及算子参数的算子重复编译，从而提升编译速度。
- 配置为`disable`：禁用算子编译磁盘缓存。
- 配置为`force`：强制刷新算子编译磁盘缓存。当用户的Python或者依赖库等发生变化时，需要指定为`force`用于清理已有的缓存。

默认配置为`enable`。

该环境变量由TorchNPU提供，PyTorch没有直接对应的环境变量。

## 配置示例

```bash
export ACL_OP_COMPILER_CACHE_MODE=enable
```

## 使用约束

- 该环境变量仅在单算子模式下可以使用，图模式不支持该环境变量。
- 开启算子编译磁盘缓存的场景下，可以通过[ACL\_OP\_COMPILER\_CACHE\_DIR](ACL_OP_COMPILER_CACHE_DIR.md)配置算子编译磁盘缓存文件存储路径。
- 如果同时通过此环境变量和torch\_npu\_option方式指定算子编译磁盘缓存模式，以代码中的torch\_npu\_option方式为优先。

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
<!-- npu="910b" id4 -->
- <term>Atlas 800I A2推理服务器</term>
<!-- end id4 -->
