# torch.distributed.tensor

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://pytorch.org/docs/2.12/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证产品暂不纳入。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[LINK](https://pytorch.org/docs/2.12/distributed.tensor.html)。

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>目录</b></font></div>

- [PyTorch DTensor (Distributed Tensor)](#pytorch-dtensor-distributed-tensor)
- [Different ways to create a DTensor](#different-ways-to-create-a-dtensor)
- [Debugging](#debugging)
- [Experimental Features](#experimental-features)

</div>

<div style="display:none;">

## &#8203;torch.distributed.tensor

</div>

## PyTorch DTensor (Distributed Tensor)

### <code><i>class</i></code> torch.distributed.tensor.DTensor

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.DTensor](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.DTensor)

**产品支持情况**：

<!-- npu="910b" id1 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="950" id3 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id3 -->

**限制与说明**：`input`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

<a class="method_anchor" id="torch_distributed_tensor_DTensor_from_local"></a>

> <font size="3">from_local()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.DTensor.from_local](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.DTensor.from_local)

**产品支持情况**：

<!-- npu="910b" id4 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id4 -->
<!-- npu="A3" id5 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id5 -->
<!-- npu="950" id6 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id6 -->

**限制与说明**：`local_tensor`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_distributed_tensor_DTensor_full_tensor"></a>

> <font size="3">full_tensor()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.DTensor.full_tensor](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.DTensor.full_tensor)

**产品支持情况**：

<!-- npu="910b" id37 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id37 -->
<!-- npu="A3" id38 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id38 -->
<!-- npu="950" id39 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id39 -->

</div>

<a class="method_anchor" id="torch_distributed_tensor_DTensor_redistribute"></a>

> <font size="3">redistribute()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.DTensor.redistribute](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.DTensor.redistribute)

**产品支持情况**：

<!-- npu="910b" id7 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id7 -->
<!-- npu="A3" id8 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id8 -->
<!-- npu="950" id9 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id9 -->

**限制与说明**：`input`仅支持bf16，fp16，fp32，fp64，uint8，int8，int32，int64，bool

</div>

<a class="method_anchor" id="torch_distributed_tensor_DTensor_to_local"></a>

> <font size="3">to_local()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.DTensor.to_local](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.DTensor.to_local)

**产品支持情况**：

<!-- npu="910b" id40 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id40 -->
<!-- npu="A3" id41 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id41 -->
<!-- npu="950" id42 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id42 -->

</div>

<a class="method_anchor" id="torch_distributed_tensor_DTensor_device_mesh"></a>

> <font size="3">device_mesh</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.DTensor.device_mesh](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.DTensor.device_mesh)

**产品支持情况**：

<!-- npu="910b" id2021 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2021 -->
<!-- npu="A3" id2022 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2022 -->
<!-- npu="950" id2023 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2023 -->

</div>

<!-- npu="910b,A3" id46 -->
<a class="method_anchor" id="torch_distributed_tensor_DTensor_placements"></a>

> <font size="3">placements</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.DTensor.placements](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.DTensor.placements)

**产品支持情况**：
<!-- end id46 -->

<!-- npu="910b" id43 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id43 -->
<!-- npu="A3" id44 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id44 -->

<!-- npu="910b,A3" id47 -->
</div>
<!-- end id47 -->

</div>

### <code><i>class</i></code> torch.distributed.tensor.placement_types.Shard

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.placement_types.Shard](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types.Shard)

**产品支持情况**：

<!-- npu="910b" id10 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id10 -->
<!-- npu="A3" id11 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id11 -->
<!-- npu="950" id12 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id12 -->

**限制与说明**：`input`仅支持bf16，fp16，fp32，fp64，uint8，int8，int32，int64，bool，complex64，complex128

</div>

### <code><i>class</i></code> torch.distributed.tensor.placement_types._StridedShard

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.placement_types._StridedShard](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types._StridedShard)

**产品支持情况**：

<!-- npu="910b" id13 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id13 -->
<!-- npu="A3" id14 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id14 -->
<!-- npu="950" id15 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id15 -->

**限制与说明**：`input`仅支持bf16，fp16，fp32，fp64，uint8，int8，int32，int64，bool

</div>

### <code><i>class</i></code> torch.distributed.tensor.placement_types.Replicate

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.placement_types.Replicate](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types.Replicate)

**产品支持情况**：

<!-- npu="910b" id34 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id34 -->
<!-- npu="A3" id35 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id35 -->
<!-- npu="950" id36 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id36 -->

</div>

### <code><i>class</i></code> torch.distributed.tensor.placement\_types.Partial

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.placement\_types.Partial](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types.Partial)

**产品支持情况**：

<!-- npu="910b" id2018 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2018 -->
<!-- npu="A3" id2019 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2019 -->
<!-- npu="950" id2020 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2020 -->

<a class="method_anchor" id="torch_distributed_tensor_placement_types_Partial_reduce_op"></a>

> <font size="3">reduce_op</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.placement_types.Partial.reduce_op](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types.Partial)

**产品支持情况**：

<!-- npu="910b" id2012 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2012 -->
<!-- npu="A3" id2013 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2013 -->
<!-- npu="950" id2014 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2014 -->

</div>

</div>


### <code><i>class</i></code> torch.distributed.tensor.placement_types.Placement

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.placement_types.Placement](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types.Placement)

**产品支持情况**：

<!-- npu="910b" id16 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id16 -->
<!-- npu="A3" id17 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id17 -->
<!-- npu="950" id18 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id18 -->

<a class="method_anchor" id="torch_distributed_tensor_placement_types_Placement_is_partial"></a>

> <font size="3">is_partial()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.placement_types.Placement.is_partial](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types.Placement.is_partial)

**产品支持情况**：

<!-- npu="910b" id2024 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2024 -->
<!-- npu="A3" id2025 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2025 -->
<!-- npu="950" id2026 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2026 -->

</div>

<a class="method_anchor" id="torch_distributed_tensor_placement_types_Placement_is_replicate"></a>

> <font size="3">is_replicate()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.placement_types.Placement.is_replicate](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types.Placement.is_replicate)

**产品支持情况**：

<!-- npu="910b" id19 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id19 -->
<!-- npu="A3" id20 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id20 -->
<!-- npu="950" id21 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id21 -->

</div>

<a class="method_anchor" id="torch_distributed_tensor_placement_types_Placement_is_shard"></a>

> <font size="3">is_shard()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.placement_types.Placement.is_shard](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types.Placement.is_shard)

**产品支持情况**：

<!-- npu="910b" id31 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id31 -->
<!-- npu="A3" id32 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id32 -->
<!-- npu="950" id33 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id33 -->

</div>

</div>

## Different ways to create a DTensor

### torch.distributed.tensor.distribute_tensor

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.distribute_tensor](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.distribute_tensor)

**产品支持情况**：

<!-- npu="910b" id28 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id28 -->
<!-- npu="A3" id29 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id29 -->
<!-- npu="950" id30 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id30 -->

**限制与说明**：`tensor`仅支持bf16，fp16，fp32，fp64，uint8，int8，int32，int64，bool

</div>

### torch.distributed.tensor.distribute_module

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.distribute_module](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.distribute_module)

**产品支持情况**：

<!-- npu="910b" id25 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id25 -->
<!-- npu="A3" id26 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id26 -->
<!-- npu="950" id27 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id27 -->

**限制与说明**：`input`仅支持bf16，fp16，fp32

</div>

## Debugging

### Debugging Tools

#### <code><i>class</i></code> torch.distributed.tensor.debug.CommDebugMode

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.debug.CommDebugMode](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.debug.CommDebugMode)

**产品支持情况**：

<!-- npu="910b" id22 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id22 -->
<!-- npu="A3" id23 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id23 -->
<!-- npu="950" id24 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id24 -->

<a class="method_anchor" id="torch_distributed_tensor_debug_CommDebugMode_generate_comm_debug_tracing_table"></a>

> <font size="3">generate_comm_debug_tracing_table()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.debug.CommDebugMode.generate_comm_debug_tracing_table](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.debug.CommDebugMode.generate_comm_debug_tracing_table)

**产品支持情况**：

<!-- npu="910b" id2006 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2006 -->
<!-- npu="A3" id2007 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2007 -->
<!-- npu="950" id2008 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2008 -->

</div>

<a class="method_anchor" id="torch_distributed_tensor_debug_CommDebugMode_generate_json_dump"></a>

> <font size="3">generate_json_dump()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.debug.CommDebugMode.generate_json_dump](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.debug.CommDebugMode.generate_json_dump)

**产品支持情况**：

<!-- npu="910b" id50 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id50 -->
<!-- npu="A3" id51 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id51 -->
<!-- npu="950" id52 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id52 -->

</div>
<a class="method_anchor" id="torch_distributed_tensor_debug_CommDebugMode_get_comm_counts"></a>

> <font size="3">get_comm_counts()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.debug.CommDebugMode.get_comm_counts](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.debug.CommDebugMode.get_comm_counts)

**产品支持情况**：

<!-- npu="910b" id55 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id55 -->
<!-- npu="A3" id56 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id56 -->
<!-- npu="950" id57 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id57 -->

</div>

<a class="method_anchor" id="torch_distributed_tensor_debug_CommDebugMode_get_total_counts"></a>

> <font size="3">get_total_counts()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.debug.CommDebugMode.get_total_counts](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.debug.CommDebugMode.get_total_counts)

**产品支持情况**：

<!-- npu="910b" id58 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id58 -->
<!-- npu="A3" id59 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id59 -->
<!-- npu="950" id60 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id60 -->

</div>

<a class="method_anchor" id="torch_distributed_tensor_debug_CommDebugMode_log_comm_debug_tracing_table_to_file"></a>

> <font size="3">log_comm_debug_tracing_table_to_file()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.debug.CommDebugMode.log_comm_debug_tracing_table_to_file](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.debug.CommDebugMode.log_comm_debug_tracing_table_to_file)

**产品支持情况**：

<!-- npu="910b" id2009 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2009 -->
<!-- npu="A3" id2010 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2010 -->
<!-- npu="950" id2011 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2011 -->

</div>

</div>

## Experimental Features

### torch.distributed.tensor.experimental.context_parallel

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.experimental.context_parallel](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.experimental.context_parallel)

**产品支持情况**：

<!-- npu="910b" id45 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id45 -->
<!-- npu="A3" id48 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id48 -->
<!-- npu="950" id49 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id49 -->

**限制与说明**：仅支持NPU fused SDPA路径；`q`/`k`/`v`仅支持BNSD布局；暂不支持`pse`、`padding_mask`、`prefix`、`actual_seq_qlen`、`actual_seq_kvlen`、`sink`以及任意非causal的attention mask；启用load balance时要求使用causal attention；暂不支持通过`torch.compile`编译为计算图

</div>

### torch.distributed.tensor.experimental.local_map

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.experimental.local_map](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.experimental.local_map)

**产品支持情况**：

<!-- npu="910b" id2015 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2015 -->
<!-- npu="A3" id2016 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2016 -->
<!-- npu="950" id2017 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2017 -->

**限制与说明**：实验性API，用于在本地分片（torch.Tensor）与DTensor之间做转换封装，不涉及具体算子实现；其分片/还原语义与社区一致。

</div>

### torch.distributed.tensor.experimental.register_sharding

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.experimental.register_sharding](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.experimental.register_sharding)

**产品支持情况**：

<!-- npu="910b" id2003 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2003 -->
<!-- npu="A3" id2004 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2004 -->
<!-- npu="950" id2005 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2005 -->

</div>
