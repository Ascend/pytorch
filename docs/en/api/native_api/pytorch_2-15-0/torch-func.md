# torch.func

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - The scope of this support list is based on the [PyTorch Community Documentation](https://docs.pytorch.org/docs/2.15/). APIs not listed in the community documentation are outside the scope of this list; APIs that exist in the community documentation but are not included in this list have not been verified yet. Use them with caution. We will update the document upon completion of verification.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://docs.pytorch.org/docs/2.15/func.api.html).

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>Contents</b></font></div>

- [Function Transforms](#function-transforms)
- [Utilities for working with torch.nn.Modules](#utilities-for-working-with-torchnnmodules)
- [Debug utilities](#debug-utilities)

</div>

<div style="display:none;">

## &#8203;torch.func

</div>

## Function Transforms

### torch.func.vmap

<div style="margin-left: 2em">

**Native Documentation**: [torch.func.vmap](https://docs.pytorch.org/docs/2.15/generated/torch.func.vmap.html)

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

</div>

### torch.func.grad

<div style="margin-left: 2em">

**Native Documentation**: [torch.func.grad](https://docs.pytorch.org/docs/2.15/generated/torch.func.grad.html)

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

</div>

### torch.func.grad_and_value

<div style="margin-left: 2em">

**Native Documentation**: [torch.func.grad_and_value](https://docs.pytorch.org/docs/2.15/generated/torch.func.grad_and_value.html)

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

</div>

### torch.func.vjp

<div style="margin-left: 2em">

**Native Documentation**: [torch.func.vjp](https://docs.pytorch.org/docs/2.15/generated/torch.func.vjp.html)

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

</div>

### torch.func.jvp

<div style="margin-left: 2em">

**Native Documentation**: [torch.func.jvp](https://docs.pytorch.org/docs/2.15/generated/torch.func.jvp.html)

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

### torch.func.linearize

<div style="margin-left: 2em">

**Native Documentation**: [torch.func.linearize](https://docs.pytorch.org/docs/2.15/generated/torch.func.linearize.html)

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

</div>

### torch.func.jacrev

<div style="margin-left: 2em">

**Native Documentation**: [torch.func.jacrev](https://docs.pytorch.org/docs/2.15/generated/torch.func.jacrev.html)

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

### torch.func.jacfwd

<div style="margin-left: 2em">

**Native Documentation**: [torch.func.jacfwd](https://docs.pytorch.org/docs/2.15/generated/torch.func.jacfwd.html)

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

### torch.func.hessian

<div style="margin-left: 2em">

**Native Documentation**: [torch.func.hessian](https://docs.pytorch.org/docs/2.15/generated/torch.func.hessian.html)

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

### torch.func.functionalize

<div style="margin-left: 2em">

**Native Documentation**: [torch.func.functionalize](https://docs.pytorch.org/docs/2.15/generated/torch.func.functionalize.html)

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

## Utilities for working with torch.nn.Modules

### torch.func.functional_call

<div style="margin-left: 2em">

**Native Documentation**: [torch.func.functional_call](https://docs.pytorch.org/docs/2.15/generated/torch.func.functional_call.html)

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

### torch.func.stack_module_state

<div style="margin-left: 2em">

**Native Documentation**: [torch.func.stack_module_state](https://docs.pytorch.org/docs/2.15/generated/torch.func.stack_module_state.html)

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

### torch.func.replace_all_batch_norm_modules_

<div style="margin-left: 2em">

**Native Documentation**: [torch.func.replace_all_batch_norm_modules_](https://docs.pytorch.org/docs/2.15/generated/torch.func.replace_all_batch_norm_modules_.html)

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

## Debug utilities

### torch.func.debug_unwrap

<div style="margin-left: 2em">

**Native Documentation**: [torch.func.debug_unwrap](https://docs.pytorch.org/docs/2.15/generated/torch.func.debug_unwrap.html)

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
