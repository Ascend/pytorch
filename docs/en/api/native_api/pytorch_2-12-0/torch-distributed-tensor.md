# torch.distributed.tensor

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - This support list is based on the [PyTorch Community Documentation](https://pytorch.org/docs/2.12/). Interfaces not listed in the community documentation are outside the scope of this list; APIs that exist in the community documentation but are not included in this list have not been verified. Use them with caution. We will update the document after verification is complete.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://pytorch.org/docs/2.12/distributed.tensor.html).

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>Contents</b></font></div>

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

**Native Documentation**: [torch.distributed.tensor.DTensor](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.DTensor)

**Support Status**:

<!-- npu="910b" id1 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="950" id3 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id3 -->

**Constraints & Notes**: `input` only supports bf16, fp16, fp32, fp64, uint8, int8, int16, int32, int64, bool, complex64, complex128

<a class="method_anchor" id="torch_distributed_tensor_DTensor_from_local"></a>

> <font size="3">from_local()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.DTensor.from_local](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.DTensor.from_local)

**Support Status**:

<!-- npu="910b" id4 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id4 -->
<!-- npu="A3" id5 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id5 -->
<!-- npu="950" id6 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id6 -->

**Constraints & Notes**: `local_tensor` only supports bf16, fp16, fp32, fp64, uint8, int8, int16, int32, int64, bool, complex64, complex128

</div>

<a class="method_anchor" id="torch_distributed_tensor_DTensor_full_tensor"></a>

> <font size="3">full_tensor()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.DTensor.full_tensor](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.DTensor.full_tensor)

**Support Status**:

<!-- npu="910b" id37 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id37 -->
<!-- npu="A3" id38 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id38 -->
<!-- npu="950" id39 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id39 -->

</div>

<a class="method_anchor" id="torch_distributed_tensor_DTensor_redistribute"></a>

> <font size="3">redistribute()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.DTensor.redistribute](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.DTensor.redistribute)

**Support Status**:

<!-- npu="910b" id7 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id7 -->
<!-- npu="A3" id8 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id8 -->
<!-- npu="950" id9 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id9 -->

**Constraints & Notes**: `input` only supports bf16, fp16, fp32, fp64, uint8, int8, int32, int64, bool

</div>

<a class="method_anchor" id="torch_distributed_tensor_DTensor_to_local"></a>

> <font size="3">to_local()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.DTensor.to_local](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.DTensor.to_local)

**Support Status**:

<!-- npu="910b" id40 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id40 -->
<!-- npu="A3" id41 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id41 -->
<!-- npu="950" id42 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id42 -->

</div>

<a class="method_anchor" id="torch_distributed_tensor_DTensor_device_mesh"></a>

> <font size="3">device_mesh</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.DTensor.device_mesh](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.DTensor.device_mesh)

**Support Status**:

<!-- npu="910b" id2021 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2021 -->
<!-- npu="A3" id2022 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2022 -->
<!-- npu="950" id2023 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2023 -->

</div>

<!-- npu="910b,A3" id46 -->
<a class="method_anchor" id="torch_distributed_tensor_DTensor_placements"></a>

> <font size="3">placements</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.DTensor.placements](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.DTensor.placements)

**Support Status**:
<!-- end id46 -->

<!-- npu="910b" id43 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id43 -->
<!-- npu="A3" id44 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id44 -->

<!-- npu="910b,A3" id47 -->
</div>
<!-- end id47 -->

</div>

### <code><i>class</i></code> torch.distributed.tensor.placement_types.Shard

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.placement_types.Shard](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types.Shard)

**Support Status**:

<!-- npu="910b" id10 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id10 -->
<!-- npu="A3" id11 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id11 -->
<!-- npu="950" id12 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id12 -->

**Constraints & Notes**: `input` only supports bf16, fp16, fp32, fp64, uint8, int8, int32, int64, bool, complex64, complex128

</div>

### <code><i>class</i></code> torch.distributed.tensor.placement_types._StridedShard

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.placement_types._StridedShard](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types._StridedShard)

**Support Status**:

<!-- npu="910b" id13 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id13 -->
<!-- npu="A3" id14 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id14 -->
<!-- npu="950" id15 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id15 -->

**Constraints & Notes**: `input` only supports bf16, fp16, fp32, fp64, uint8, int8, int32, int64, bool

</div>

### <code><i>class</i></code> torch.distributed.tensor.placement_types.Replicate

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.placement_types.Replicate](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types.Replicate)

**Support Status**:

<!-- npu="910b" id34 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id34 -->
<!-- npu="A3" id35 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id35 -->
<!-- npu="950" id36 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id36 -->

</div>

### <code><i>class</i></code> torch.distributed.tensor.placement\_types.Partial

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.placement\_types.Partial](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types.Partial)

**Support Status**:

<!-- npu="910b" id2018 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2018 -->
<!-- npu="A3" id2019 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2019 -->
<!-- npu="950" id2020 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2020 -->

<a class="method_anchor" id="torch_distributed_tensor_placement_types_Partial_reduce_op"></a>

> <font size="3">reduce_op</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.placement_types.Partial.reduce_op](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types.Partial)

**Support Status**:

<!-- npu="910b" id2012 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2012 -->
<!-- npu="A3" id2013 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2013 -->
<!-- npu="950" id2014 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2014 -->

</div>

</div>


### <code><i>class</i></code> torch.distributed.tensor.placement_types.Placement

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.placement_types.Placement](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types.Placement)

**Support Status**:

<!-- npu="910b" id16 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id16 -->
<!-- npu="A3" id17 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id17 -->
<!-- npu="950" id18 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id18 -->

<a class="method_anchor" id="torch_distributed_tensor_placement_types_Placement_is_partial"></a>

> <font size="3">is_partial()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.placement_types.Placement.is_partial](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types.Placement.is_partial)

**Support Status**:

<!-- npu="910b" id2024 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2024 -->
<!-- npu="A3" id2025 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2025 -->
<!-- npu="950" id2026 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2026 -->

</div>

<a class="method_anchor" id="torch_distributed_tensor_placement_types_Placement_is_replicate"></a>

> <font size="3">is_replicate()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.placement_types.Placement.is_replicate](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types.Placement.is_replicate)

**Support Status**:

<!-- npu="910b" id19 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id19 -->
<!-- npu="A3" id20 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id20 -->
<!-- npu="950" id21 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id21 -->

</div>

<a class="method_anchor" id="torch_distributed_tensor_placement_types_Placement_is_shard"></a>

> <font size="3">is_shard()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.placement_types.Placement.is_shard](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.placement_types.Placement.is_shard)

**Support Status**:

<!-- npu="910b" id31 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id31 -->
<!-- npu="A3" id32 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id32 -->
<!-- npu="950" id33 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id33 -->

</div>

</div>

## Different ways to create a DTensor

### torch.distributed.tensor.distribute_tensor

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.distribute_tensor](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.distribute_tensor)

**Support Status**:

<!-- npu="910b" id28 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id28 -->
<!-- npu="A3" id29 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id29 -->
<!-- npu="950" id30 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id30 -->

**Constraints & Notes**: `tensor` only supports bf16, fp16, fp32, fp64, uint8, int8, int32, int64, bool

</div>

### torch.distributed.tensor.distribute_module

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.distribute_module](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.distribute_module)

**Support Status**:

<!-- npu="910b" id25 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id25 -->
<!-- npu="A3" id26 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id26 -->
<!-- npu="950" id27 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id27 -->

**Constraints & Notes**: `input` only supports bf16, fp16, fp32

</div>

## Debugging

### Debugging Tools

#### <code><i>class</i></code> torch.distributed.tensor.debug.CommDebugMode

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.debug.CommDebugMode](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.debug.CommDebugMode)

**Support Status**:

<!-- npu="910b" id22 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id22 -->
<!-- npu="A3" id23 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id23 -->
<!-- npu="950" id24 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id24 -->

<a class="method_anchor" id="torch_distributed_tensor_debug_CommDebugMode_generate_comm_debug_tracing_table"></a>

> <font size="3">generate_comm_debug_tracing_table()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.debug.CommDebugMode.generate_comm_debug_tracing_table](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.debug.CommDebugMode.generate_comm_debug_tracing_table)

**Support Status**:

<!-- npu="910b" id2006 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2006 -->
<!-- npu="A3" id2007 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2007 -->
<!-- npu="950" id2008 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2008 -->

</div>

<a class="method_anchor" id="torch_distributed_tensor_debug_CommDebugMode_generate_json_dump"></a>

> <font size="3">generate_json_dump()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.debug.CommDebugMode.generate_json_dump](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.debug.CommDebugMode.generate_json_dump)

**Support Status**:

<!-- npu="910b" id50 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id50 -->
<!-- npu="A3" id51 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id51 -->
<!-- npu="950" id52 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id52 -->

</div>
<a class="method_anchor" id="torch_distributed_tensor_debug_CommDebugMode_get_comm_counts"></a>

> <font size="3">get_comm_counts()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.debug.CommDebugMode.get_comm_counts](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.debug.CommDebugMode.get_comm_counts)

**Support Status**:

<!-- npu="910b" id55 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id55 -->
<!-- npu="A3" id56 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id56 -->
<!-- npu="950" id57 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id57 -->

</div>

<a class="method_anchor" id="torch_distributed_tensor_debug_CommDebugMode_get_total_counts"></a>

> <font size="3">get_total_counts()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.debug.CommDebugMode.get_total_counts](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.debug.CommDebugMode.get_total_counts)

**Support Status**:

<!-- npu="910b" id58 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id58 -->
<!-- npu="A3" id59 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id59 -->
<!-- npu="950" id60 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id60 -->

</div>

<a class="method_anchor" id="torch_distributed_tensor_debug_CommDebugMode_log_comm_debug_tracing_table_to_file"></a>

> <font size="3">log_comm_debug_tracing_table_to_file()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.debug.CommDebugMode.log_comm_debug_tracing_table_to_file](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.debug.CommDebugMode.log_comm_debug_tracing_table_to_file)

**Support Status**:

<!-- npu="910b" id2009 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2009 -->
<!-- npu="A3" id2010 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2010 -->
<!-- npu="950" id2011 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2011 -->

</div>

</div>

## Experimental Features

### torch.distributed.tensor.experimental.context_parallel

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.experimental.context_parallel](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.experimental.context_parallel)

**Support Status**:

<!-- npu="910b" id45 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id45 -->
<!-- npu="A3" id48 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id48 -->
<!-- npu="950" id49 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id49 -->

**Constraints & Notes**: Only the NPU fused SDPA path is supported; `q`/`k`/`v` only support the BNSD layout; `pse`, `padding_mask`, `prefix`, `actual_seq_qlen`, `actual_seq_kvlen`, `sink`, and any non-causal attention mask are not currently supported; causal attention is required when load balance is enabled; compiling into a compute graph through `torch.compile` is not currently supported.

</div>

### torch.distributed.tensor.experimental.local_map

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.experimental.local_map](https://pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.experimental.local_map)

**Support Status**:

<!-- npu="910b" id2015 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2015 -->
<!-- npu="A3" id2016 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2016 -->
<!-- npu="950" id2017 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2017 -->

**Constraints & Notes**: Experimental API. It provides a wrapper for converting between local shards (`torch.Tensor`) and DTensor, and does not involve specific operator implementations. Its sharding/redistribution semantics are consistent with the community.

</div>

### torch.distributed.tensor.experimental.register_sharding

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.tensor.experimental.register_sharding](https://docs.pytorch.org/docs/2.12/distributed.tensor.html#torch.distributed.tensor.experimental.register_sharding)

**Support Status**:

<!-- npu="910b" id2003 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2003 -->
<!-- npu="A3" id2004 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2004 -->
<!-- npu="950" id2005 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2005 -->

</div>
