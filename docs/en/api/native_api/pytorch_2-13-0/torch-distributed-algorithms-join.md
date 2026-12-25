# torch.distributed.algorithms.join

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - The scope of this support list is subject to the [PyTorch Community Documentation](https://pytorch.org/docs/2.13/). APIs not listed in the community documentation are outside the scope of this list. APIs that exist in the community documentation but are not included in this list have not been verified yet. Use them with caution. We will update the document after verification is complete.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://pytorch.org/docs/2.13/distributed.algorithms.join.html).

<div style="display:none;">

## &#8203;torch.distributed.algorithms.join

</div>

<!-- npu="910b,A3" id41 -->
<!-- npu="910b,A3" id27 -->
### <code><i>class</i></code> torch.distributed.algorithms.Join
<!-- end id27 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id28 -->
**Native Documentation**: [torch.distributed.algorithms.Join](https://pytorch.org/docs/2.13/distributed.algorithms.join.html#torch.distributed.algorithms.Join)

**Support Status**:
<!-- end id28 -->

<!-- npu="910b" id1 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->

<!-- npu="910b,A3" id29 -->
<a class="method_anchor" id="torch_distributed_algorithms_Join_notify_join_context"></a>

> <font size="3">notify_join_context()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.algorithms.Join.notify_join_context](https://pytorch.org/docs/2.13/distributed.algorithms.join.html#torch.distributed.algorithms.Join.notify_join_context)

**Support Status**:
<!-- end id29 -->

<!-- npu="910b" id4 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id4 -->
<!-- npu="A3" id5 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id5 -->

<!-- npu="910b,A3" id30 -->
</div>
<!-- end id30 -->

</div>
<!-- end id41 -->

<!-- npu="910b,A3,950" id31 -->
### <code><i>class</i></code> torch.distributed.algorithms.Joinable
<!-- end id31 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id32 -->
**Native Documentation**: [torch.distributed.algorithms.Joinable](https://pytorch.org/docs/2.13/distributed.algorithms.join.html#torch.distributed.algorithms.Joinable)

**Support Status**:
<!-- end id32 -->

<!-- npu="910b" id7 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id7 -->
<!-- npu="A3" id8 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id8 -->

<a class="method_anchor" id="torch_distributed_algorithms_Joinable_join_device"></a>

> <font size="3">join_device()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.algorithms.Joinable.join_device](https://pytorch.org/docs/2.13/distributed.algorithms.join.html#torch.distributed.algorithms.Joinable.join_device)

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

<a class="method_anchor" id="torch_distributed_algorithms_Joinable_join_hook"></a>

> <font size="3">join_hook()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.algorithms.Joinable.join_hook](https://pytorch.org/docs/2.13/distributed.algorithms.join.html#torch.distributed.algorithms.Joinable.join_hook)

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

</div>

<!-- npu="910b,A3" id33 -->
<a class="method_anchor" id="torch_distributed_algorithms_Joinable_join_process_group"></a>

> <font size="3">join_process_group()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.algorithms.Joinable.join_process_group](https://pytorch.org/docs/2.13/distributed.algorithms.join.html#torch.distributed.algorithms.Joinable.join_process_group)

**Support Status**:
<!-- end id33 -->

<!-- npu="910b" id16 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id16 -->
<!-- npu="A3" id17 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id17 -->

<!-- npu="910b,A3" id34 -->
</div>
<!-- end id34 -->

</div>

<!-- npu="910b,A3" id42 -->
<!-- npu="910b,A3" id35 -->
### <code><i>class</i></code> torch.distributed.algorithms.JoinHook
<!-- end id35 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id36 -->
**Native Documentation**: [torch.distributed.algorithms.JoinHook](https://pytorch.org/docs/2.13/distributed.algorithms.join.html#torch.distributed.algorithms.JoinHook)

**Support Status**:
<!-- end id36 -->

<!-- npu="910b" id19 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id19 -->
<!-- npu="A3" id20 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id20 -->

<!-- npu="910b,A3" id37 -->
<a class="method_anchor" id="torch_distributed_algorithms_JoinHook_main_hook"></a>

> <font size="3">main_hook()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.algorithms.JoinHook.main_hook](https://pytorch.org/docs/2.13/distributed.algorithms.join.html#torch.distributed.algorithms.JoinHook.main_hook)

**Support Status**:
<!-- end id37 -->

<!-- npu="910b" id22 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id22 -->
<!-- npu="A3" id23 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id23 -->

<!-- npu="910b,A3" id38 -->
</div>
<!-- end id38 -->

<!-- npu="910b,A3" id39 -->
<a class="method_anchor" id="torch_distributed_algorithms_JoinHook_post_hook"></a>

> <font size="3">post_hook()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.algorithms.JoinHook.post_hook](https://pytorch.org/docs/2.13/distributed.algorithms.join.html#torch.distributed.algorithms.JoinHook.post_hook)

**Support Status**:
<!-- end id39 -->

<!-- npu="910b" id25 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id25 -->
<!-- npu="A3" id26 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id26 -->

<!-- npu="910b,A3" id40 -->
</div>
<!-- end id40 -->

</div>
<!-- end id42 -->
