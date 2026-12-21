# OOM\_SNAPSHOT\_PATH

## 功能描述

通过此环境变量可配置在内存不足报错时内存数据的保存路径。

- 未配置时，内存数据默认保存至当前路径。
- 配置时，内存数据保存至指定目录。可填写绝对路径或相对于当前工作目录的路径，末尾的斜杠可省略。目录需已存在且运行进程具有写入权限。

此环境变量默认为未配置。

## 配置示例

```bash
export OOM_SNAPSHOT_PATH="/home/usr/"
```

## 使用约束

当[OOM\_SNAPSHOT\_ENABLE](OOM_SNAPSHOT_ENABLE.md)配置为“1”或“2”时，此目录用于保存对应的内存数据。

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
