# INDUCTOR\_ASCEND\_AGGRESSIVE\_AUTOTUNE

## 功能描述

控制是否启用Ascend后端的激进自动调优，默认值为“0”。

- 默认值为“0”：关闭激进自动调优。
- 配置为“1”：开启激进自动调优，在支持的调优路径中对候选内核进行批量性能测量。

## 配置示例

```bash
export INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1
```

## 使用约束

无

## 支持的型号

<!-- npu="950" id1 -->
<term>Ascend 950DT系列产品</term>
<!-- end id1 -->
