# torch.distributed.fsdp

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - The scope of this support list is based on the [PyTorch Community Documentation](https://docs.pytorch.org/docs/2.15/). Interfaces not listed in the community documentation are outside the scope of this list. APIs that exist in the community documentation but are not included in this list have not been verified yet. Use them with caution. We will update the document after the verification is complete.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://docs.pytorch.org/docs/2.15/fsdp.html).

<div style="display:none;">

## &#8203;torch.distributed.fsdp

</div>

### <code><i>class</i></code> torch.distributed.fsdp.FullyShardedDataParallel

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel)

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

**Constraints & Notes**:

- `input` only supports bf16, fp16, fp32
- When using FSDP in Ascend NPU scenarios, it is recommended to pass device-related parameters such as `device_id=torch.device("npu:0")`

<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_apply"></a>

> <font size="3">apply()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.apply](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.apply)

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

</div>

<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_check_is_root"></a>

> <font size="3">check_is_root()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.check_is_root](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.check_is_root)

**Support Status**:

<!-- npu="910b" id7 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id7 -->
<!-- npu="A3" id8 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id8 -->
<!-- npu="950" id139 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id139 -->

</div>

<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_clip_grad_norm_"></a>

> <font size="3">clip_grad_norm_()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.clip_grad_norm_](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.clip_grad_norm_)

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

</div>

<!-- npu="950" id169 -->
<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_flatten_sharded_optim_state_dict"></a>

> <font size="3">flatten_sharded_optim_state_dict()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.flatten\_sharded\_optim\_state\_dict](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.flatten_sharded_optim_state_dict)

**Support Status**:

<!-- npu="950" id168 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id168 -->

</div>

<!-- end id169 -->

<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_forward"></a>

> <font size="3">forward()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.forward](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.forward)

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

</div>

<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_fsdp_modules"></a>

> <font size="3">fsdp_modules()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.fsdp_modules](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.fsdp_modules)

**Support Status**:

<!-- npu="910b" id19 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id19 -->
<!-- npu="A3" id20 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id20 -->
<!-- npu="950" id140 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id140 -->

</div>

<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_full_optim_state_dict"></a>

> <font size="3">full_optim_state_dict()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.full_optim_state_dict](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.full_optim_state_dict)

**Support Status**:

<!-- npu="910b" id22 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id22 -->
<!-- npu="A3" id23 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id23 -->
<!-- npu="950" id141 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id141 -->

</div>

<!-- npu="950" id155 -->
<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_get_state_dict_type"></a>

> <font size="3">get_state_dict_type()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.get\_state\_dict\_type](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.get_state_dict_type)

**Support Status**:

<!-- npu="950" id154 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id154 -->

</div>

<!-- end id155 -->

<!-- npu="950" id171 -->
<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_module"></a>

> <font size="3">module</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.module](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.module)

**Support Status**:

<!-- npu="950" id170 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id170 -->

</div>

<!-- end id171 -->

<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_named_buffers"></a>

> <font size="3">named_buffers()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.named_buffers](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.named_buffers)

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

<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_named_parameters"></a>

> <font size="3">named_parameters()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.named_parameters](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.named_parameters)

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

<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_no_sync"></a>

> <font size="3">no_sync()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.no_sync](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.no_sync)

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

<!-- npu="950" id157 -->
<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_optim_state_dict"></a>

> <font size="3">optim_state_dict()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.optim\_state\_dict](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.optim_state_dict)

**Support Status**:

<!-- npu="950" id156 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id156 -->

</div>

<!-- end id157 -->

<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_optim_state_dict_to_load"></a>

> <font size="3">optim_state_dict_to_load()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.optim_state_dict_to_load](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.optim_state_dict_to_load)

**Support Status**:

<!-- npu="910b" id43 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id43 -->
<!-- npu="A3" id44 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id44 -->
<!-- npu="950" id142 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id142 -->

</div>

<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_register_comm_hook"></a>

> <font size="3">register_comm_hook()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.register_comm_hook](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.register_comm_hook)

**Support Status**:

<!-- npu="910b" id46 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id46 -->
<!-- npu="A3" id47 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id47 -->
<!-- npu="950" id48 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id48 -->

</div>

<!-- npu="950" id159 -->
<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_rekey_optim_state_dict"></a>

> <font size="3">rekey_optim_state_dict()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.rekey\_optim\_state\_dict](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.rekey_optim_state_dict)

**Support Status**:

<!-- npu="950" id158 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id158 -->

</div>

<!-- end id159 -->

<!-- npu="950" id161 -->
<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_scatter_full_optim_state_dict"></a>

> <font size="3">scatter_full_optim_state_dict()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.scatter\_full\_optim\_state\_dict](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.scatter_full_optim_state_dict)

**Support Status**:

<!-- npu="950" id160 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id160 -->

</div>

<!-- end id161 -->

<!-- npu="950" id163 -->
<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_set_state_dict_type"></a>

> <font size="3">set_state_dict_type()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.set\_state\_dict\_type](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.set_state_dict_type)

**Support Status**:

<!-- npu="950" id162 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id162 -->

</div>

<!-- end id163 -->

<!-- npu="950" id165 -->
<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_shard_full_optim_state_dict"></a>

> <font size="3">shard_full_optim_state_dict()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.shard\_full\_optim\_state\_dict](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.shard_full_optim_state_dict)

**Support Status**:

<!-- npu="950" id164 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id164 -->

</div>

<!-- end id165 -->

<!-- npu="950" id173 -->
<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_sharded_optim_state_dict"></a>

> <font size="3">sharded_optim_state_dict()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.sharded\_optim\_state\_dict](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.sharded_optim_state_dict)

**Support Status**:

<!-- npu="950" id172 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id172 -->

</div>

<!-- end id173 -->

<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_state_dict_type"></a>

> <font size="3">state_dict_type()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.state_dict_type](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.state_dict_type)

**Support Status**:

<!-- npu="910b" id64 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id64 -->
<!-- npu="A3" id65 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id65 -->
<!-- npu="950" id143 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id143 -->

</div>

<!-- npu="950" id167 -->
<a class="method_anchor" id="torch_distributed_fsdp_FullyShardedDataParallel_summon_full_params"></a>

> <font size="3">summon_full_params()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullyShardedDataParallel.summon\_full\_params](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.summon_full_params)

**Support Status**:

<!-- npu="950" id166 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id166 -->

</div>

<!-- end id167 -->

</div>

### <code><i>class</i></code> torch.distributed.fsdp.BackwardPrefetch

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.BackwardPrefetch](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.BackwardPrefetch)

**Support Status**:

<!-- npu="910b" id70 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id70 -->
<!-- npu="A3" id71 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id71 -->
<!-- npu="950" id72 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id72 -->

</div>

### <code><i>class</i></code> torch.distributed.fsdp.ShardingStrategy

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.ShardingStrategy](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.ShardingStrategy)

**Support Status**:

<!-- npu="910b" id73 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id73 -->
<!-- npu="A3" id74 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id74 -->
<!-- npu="950" id75 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id75 -->

</div>

### <code><i>class</i></code> torch.distributed.fsdp.MixedPrecision

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.MixedPrecision](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.MixedPrecision)

**Support Status**:

<!-- npu="910b" id76 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id76 -->
<!-- npu="A3" id77 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id77 -->
<!-- npu="950" id78 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id78 -->

</div>

### <code><i>class</i></code> torch.distributed.fsdp.CPUOffload

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.CPUOffload](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.CPUOffload)

**Support Status**:

<!-- npu="910b" id79 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id79 -->
<!-- npu="A3" id80 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id80 -->
<!-- npu="950" id81 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id81 -->

</div>

<!-- npu="910b,A3" id118 -->
### <code><i>class</i></code> torch.distributed.fsdp.StateDictConfig

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.StateDictConfig](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.StateDictConfig)

**Support Status**:
<!-- end id118 -->

<!-- npu="910b" id82 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id82 -->
<!-- npu="A3" id83 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id83 -->

<!-- npu="910b,A3" id119 -->
</div>
<!-- end id119 -->

### <code><i>class</i></code> torch.distributed.fsdp.FullStateDictConfig

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullStateDictConfig](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullStateDictConfig)

**Support Status**:

<!-- npu="910b" id85 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id85 -->
<!-- npu="A3" id86 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id86 -->
<!-- npu="950" id144 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id144 -->

</div>

### <code><i>class</i></code> torch.distributed.fsdp.ShardedStateDictConfig

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.ShardedStateDictConfig](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.ShardedStateDictConfig)

**Support Status**:

<!-- npu="910b" id88 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id88 -->
<!-- npu="A3" id89 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id89 -->
<!-- npu="950" id145 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id145 -->

</div>

<!-- npu="910b,A3" id124 -->
### <code><i>class</i></code> torch.distributed.fsdp.LocalStateDictConfig

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.LocalStateDictConfig](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.LocalStateDictConfig)

**Support Status**:
<!-- end id124 -->

<!-- npu="910b" id91 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id91 -->
<!-- npu="A3" id92 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id92 -->

<!-- npu="910b,A3" id125 -->
</div>
<!-- end id125 -->

<!-- npu="910b,A3" id126 -->
### <code><i>class</i></code> torch.distributed.fsdp.OptimStateDictConfig

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.OptimStateDictConfig](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.OptimStateDictConfig)

**Support Status**:
<!-- end id126 -->

<!-- npu="910b" id94 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id94 -->
<!-- npu="A3" id95 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id95 -->

<!-- npu="910b,A3" id127 -->
</div>
<!-- end id127 -->

### <code><i>class</i></code> torch.distributed.fsdp.FullOptimStateDictConfig

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FullOptimStateDictConfig](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.FullOptimStateDictConfig)

**Support Status**:

<!-- npu="910b" id97 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id97 -->
<!-- npu="A3" id98 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id98 -->
<!-- npu="950" id146 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id146 -->

</div>

### <code><i>class</i></code> torch.distributed.fsdp.ShardedOptimStateDictConfig

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.ShardedOptimStateDictConfig](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.ShardedOptimStateDictConfig)

**Support Status**:

<!-- npu="910b" id100 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id100 -->
<!-- npu="A3" id101 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id101 -->
<!-- npu="950" id147 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id147 -->

</div>

<!-- npu="910b,A3" id132 -->
### <code><i>class</i></code> torch.distributed.fsdp.LocalOptimStateDictConfig

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.LocalOptimStateDictConfig](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.LocalOptimStateDictConfig)

**Support Status**:
<!-- end id132 -->

<!-- npu="910b" id103 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id103 -->
<!-- npu="A3" id104 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id104 -->

<!-- npu="910b,A3" id133 -->
</div>
<!-- end id133 -->

<!-- npu="910b,A3" id134 -->
### <code><i>class</i></code> torch.distributed.fsdp.StateDictSettings

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.StateDictSettings](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.StateDictSettings)

**Support Status**:
<!-- end id134 -->

<!-- npu="910b" id106 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id106 -->
<!-- npu="A3" id107 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id107 -->

<!-- npu="910b,A3" id135 -->
</div>
<!-- end id135 -->

### torch.distributed.fsdp.wrap.enable_wrap

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.wrap.enable_wrap](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.wrap.enable_wrap)

**Support Status**:

<!-- npu="910b" id136 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id136 -->
<!-- npu="A3" id137 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id137 -->
<!-- npu="950" id138 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id138 -->

</div>

<!-- npu="950" id149 -->

<!-- npu="950" id153 -->
### torch.distributed.fsdp.wrap.lambda\_auto\_wrap\_policy

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.wrap.lambda\_auto\_wrap\_policy](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.wrap.lambda_auto_wrap_policy)

**Support Status**:

<!-- npu="950" id152 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id152 -->

</div>

<!-- end id153 -->

### torch.distributed.fsdp.wrap.size\_based\_auto\_wrap\_policy

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.wrap.size\_based\_auto\_wrap\_policy](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.wrap.size_based_auto_wrap_policy)

**Support Status**:

<!-- npu="950" id148 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id148 -->

</div>

<!-- end id149 -->

<!-- npu="950" id151 -->
### torch.distributed.fsdp.wrap.transformer\_auto\_wrap\_policy

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.wrap.transformer\_auto\_wrap\_policy](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.wrap.transformer_auto_wrap_policy)

**Support Status**:

<!-- npu="950" id150 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id150 -->

</div>

<!-- end id151 -->
