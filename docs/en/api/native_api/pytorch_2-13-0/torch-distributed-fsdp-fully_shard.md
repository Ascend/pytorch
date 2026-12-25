# torch.distributed.fsdp.fully_shard

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - The scope of this support list is subject to the [PyTorch Community Documentation](https://pytorch.org/docs/2.13/). APIs not listed in the community documentation are outside the scope of this list. APIs that exist in the community documentation but are not included in this list have not been verified yet. Use them with caution. We will update the document after verification is complete.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html).

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>Contents</b></font></div>

- [PyTorch FSDP2 (fully_shard)](#pytorch-fsdp2-fully_shard)
- [PyTorch FSDP2 ( fully_shard )](#pytorch-fsdp2--fully_shard-)

</div>

<div style="display:none;">

## &#8203;torch.distributed.fsdp.fully_shard

</div>

## PyTorch FSDP2 (fully_shard)

### torch.distributed.fsdp.fully_shard

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.fully_shard](https://pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.fully_shard)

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

**Constraints & Notes**: `input` only supports bf16, fp16, fp32

</div>

<!-- npu="950" id8 -->

<!-- npu="950" id10 -->
### <code><i>class</i></code> torch.distributed.fsdp.MixedPrecisionPolicy

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.MixedPrecisionPolicy](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.MixedPrecisionPolicy)

**Support Status**:

<!-- npu="950" id9 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id9 -->

</div>

<!-- end id10 -->

<!-- npu="950" id12 -->
### <code><i>class</i></code> torch.distributed.fsdp.OffloadPolicy

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.OffloadPolicy](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.OffloadPolicy)

**Support Status**:

<!-- npu="950" id11 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id11 -->

</div>

<!-- end id12 -->

### <code><i>class</i></code> torch.distributed.fsdp.CPUOffloadPolicy

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.CPUOffloadPolicy](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.CPUOffloadPolicy)

**Support Status**:

<!-- npu="950" id7 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id7 -->

</div>

<!-- end id8 -->

## PyTorch FSDP2 ( fully_shard )

### <code><i>class</i></code> torch.distributed.fsdp.FSDPModule

<div style="margin-left: 2em">

<!-- npu="950" id14 -->
**Native Documentation**: [torch.distributed.fsdp.FSDPModule](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.FSDPModule)

**Support Status**:

<!-- npu="950" id13 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id13 -->

<!-- end id14 -->

<!-- npu="950" id16 -->
<a class="method_anchor" id="torch_distributed_fsdp_FSDPModule_reshard"></a>

> <font size="3">reshard()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FSDPModule.reshard](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.FSDPModule.reshard)

**Support Status**:

<!-- npu="950" id15 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id15 -->

</div>

<!-- end id16 -->

<!-- npu="950" id18 -->
<a class="method_anchor" id="torch_distributed_fsdp_FSDPModule_set_all_reduce_hook"></a>

> <font size="3">set_all_reduce_hook()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FSDPModule.set\_all\_reduce\_hook](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.FSDPModule.set_all_reduce_hook)

**Support Status**:

<!-- npu="950" id17 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id17 -->

</div>

<!-- end id18 -->

<!-- npu="950" id20 -->
<a class="method_anchor" id="torch_distributed_fsdp_FSDPModule_set_is_last_backward"></a>

> <font size="3">set_is_last_backward()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FSDPModule.set\_is\_last\_backward](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.FSDPModule.set_is_last_backward)

**Support Status**:

<!-- npu="950" id19 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id19 -->

</div>

<!-- end id20 -->

<!-- npu="950" id22 -->
<a class="method_anchor" id="torch_distributed_fsdp_FSDPModule_set_modules_to_backward_prefetch"></a>

> <font size="3">set_modules_to_backward_prefetch()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FSDPModule.set\_modules\_to\_backward\_prefetch](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.FSDPModule.set_modules_to_backward_prefetch)

**Support Status**:

<!-- npu="950" id21 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id21 -->

</div>

<!-- end id22 -->

<!-- npu="950" id24 -->
<a class="method_anchor" id="torch_distributed_fsdp_FSDPModule_set_modules_to_forward_prefetch"></a>

> <font size="3">set_modules_to_forward_prefetch()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FSDPModule.set\_modules\_to\_forward\_prefetch](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.FSDPModule.set_modules_to_forward_prefetch)

**Support Status**:

<!-- npu="950" id23 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id23 -->

</div>

<!-- end id24 -->

<!-- npu="950" id26 -->
<a class="method_anchor" id="torch_distributed_fsdp_FSDPModule_set_post_optim_event"></a>

> <font size="3">set_post_optim_event()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FSDPModule.set\_post\_optim\_event](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.FSDPModule.set_post_optim_event)

**Support Status**:

<!-- npu="950" id25 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id25 -->

</div>

<!-- end id26 -->

<!-- npu="950" id28 -->
<a class="method_anchor" id="torch_distributed_fsdp_FSDPModule_set_reduce_scatter_divide_factor"></a>

> <font size="3">set_reduce_scatter_divide_factor()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FSDPModule.set\_reduce\_scatter\_divide\_factor](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.FSDPModule.set_reduce_scatter_divide_factor)

**Support Status**:

<!-- npu="950" id27 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id27 -->

</div>

<!-- end id28 -->

<!-- npu="950" id30 -->
<a class="method_anchor" id="torch_distributed_fsdp_FSDPModule_set_requires_all_reduce"></a>

> <font size="3">set_requires_all_reduce()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FSDPModule.set\_requires\_all\_reduce](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.FSDPModule.set_requires_all_reduce)

**Support Status**:

<!-- npu="950" id29 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id29 -->

</div>

<!-- end id30 -->

<!-- npu="950" id32 -->
<a class="method_anchor" id="torch_distributed_fsdp_FSDPModule_set_requires_gradient_sync"></a>

> <font size="3">set_requires_gradient_sync()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FSDPModule.set\_requires\_gradient\_sync](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.FSDPModule.set_requires_gradient_sync)

**Support Status**:

<!-- npu="950" id31 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id31 -->

</div>

<!-- end id32 -->

<!-- npu="950" id34 -->
<a class="method_anchor" id="torch_distributed_fsdp_FSDPModule_set_reshard_after_backward"></a>

> <font size="3">set_reshard_after_backward()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FSDPModule.set\_reshard\_after\_backward](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.FSDPModule.set_reshard_after_backward)

**Support Status**:

<!-- npu="950" id33 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id33 -->

</div>

<!-- end id34 -->

<!-- npu="950" id36 -->
<a class="method_anchor" id="torch_distributed_fsdp_FSDPModule_set_unshard_in_backward"></a>

> <font size="3">set_unshard_in_backward()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FSDPModule.set\_unshard\_in\_backward](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.FSDPModule.set_unshard_in_backward)

**Support Status**:

<!-- npu="950" id35 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id35 -->

</div>

<!-- end id36 -->

<a class="method_anchor" id="torch_distributed_fsdp_FSDPModule_unshard"></a>

> <font size="3">unshard()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.FSDPModule.unshard](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.FSDPModule.unshard)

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

</div>

### torch.distributed.fsdp.register_fsdp_forward_method

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.register_fsdp_forward_method](https://docs.pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.register_fsdp_forward_method)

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

### <code><i>class</i></code> torch.distributed.fsdp.UnshardHandle

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.UnshardHandle](https://pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.UnshardHandle)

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

<a class="method_anchor" id="torch_distributed_fsdp_UnshardHandle_wait"></a>

> <font size="3">wait()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.fsdp.UnshardHandle.wait](https://pytorch.org/docs/2.13/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.UnshardHandle.wait)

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
