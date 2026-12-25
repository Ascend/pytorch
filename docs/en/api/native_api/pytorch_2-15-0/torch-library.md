# torch.library

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - The scope of this support list is based on the [PyTorch Community Documentation](https://docs.pytorch.org/docs/2.15/). APIs not listed in the community documentation are outside the scope of this list; APIs that exist in the community documentation but are not included in this list have not been verified yet. Use them with caution. We will update the document upon completion of verification.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://docs.pytorch.org/docs/2.15/library.html).

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>Contents</b></font></div>

- [Testing custom ops](#testing-custom-ops)
- [Creating new custom ops in Python](#creating-new-custom-ops-in-python)
- [Extending custom ops (created from Python or C++)](#extending-custom-ops-created-from-python-or-c)
- [Low-level APIs](#low-level-apis)

</div>

<div style="display:none;">

## &#8203;torch.library

</div>

## Testing custom ops

### torch.library.opcheck

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.opcheck](https://docs.pytorch.org/docs/2.15/library.html#torch.library.opcheck)

**Support Status**:

<!-- npu="910b" id15 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id15 -->
<!-- npu="A3" id16 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id16 -->

</div>

## Creating new custom ops in Python

### torch.library.custom_op

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.custom_op](https://docs.pytorch.org/docs/2.15/library.html#torch.library.custom_op)

**Support Status**:

<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->
<!-- npu="A3" id4 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id4 -->

</div>

## Extending custom ops (created from Python or C++)

### torch.library.register_kernel

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.register_kernel](https://docs.pytorch.org/docs/2.15/library.html#torch.library.register_kernel)

**Support Status**:

<!-- npu="910b" id21 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id21 -->
<!-- npu="A3" id22 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id22 -->

</div>

### torch.library.register_autograd

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.register_autograd](https://docs.pytorch.org/docs/2.15/library.html#torch.library.register_autograd)

**Support Status**:

<!-- npu="910b" id17 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id17 -->
<!-- npu="A3" id18 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id18 -->

</div>

### torch.library.register_fake

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.register_fake](https://docs.pytorch.org/docs/2.15/library.html#torch.library.register_fake)

**Support Status**:

<!-- npu="910b" id19 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id19 -->
<!-- npu="A3" id20 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id20 -->

</div>

### torch.library.register_vmap

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.register_vmap](https://docs.pytorch.org/docs/2.15/library.html#torch.library.register_vmap)

**Support Status**:

<!-- npu="910b" id25 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id25 -->
<!-- npu="A3" id26 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id26 -->

</div>

### torch.library.get_ctx

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.get_ctx](https://docs.pytorch.org/docs/2.15/library.html#torch.library.get_ctx)

**Support Status**:

<!-- npu="910b" id7 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id7 -->
<!-- npu="A3" id8 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id8 -->

</div>

### torch.library.register_torch_dispatch

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.register_torch_dispatch](https://docs.pytorch.org/docs/2.15/library.html#torch.library.register_torch_dispatch)

**Support Status**:

<!-- npu="910b" id23 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id23 -->
<!-- npu="A3" id24 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id24 -->

</div>

### torch.library.infer_schema

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.infer_schema](https://docs.pytorch.org/docs/2.15/library.html#torch.library.infer_schema)

**Support Status**:

<!-- npu="910b" id13 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id13 -->
<!-- npu="A3" id14 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id14 -->

</div>

## Low-level APIs

### <code><i>class</i></code> torch.library.Library

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.Library](https://docs.pytorch.org/docs/2.15/library.html#torch.library.Library)

**Support Status**:

<!-- npu="910b" id1 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="950" id35 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id35 -->

<!-- npu="910b,A3,950" id43 -->
<a class="method_anchor" id="torch_library_Library_define"></a>

> <font size="3">define()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.Library.define](https://docs.pytorch.org/docs/2.15/library.html#torch.library.Library.define)

**Support Status**:
<!-- end id43 -->

<!-- npu="910b" id27 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id27 -->
<!-- npu="A3" id28 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id28 -->
<!-- npu="950" id36 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id36 -->

<!-- npu="910b,A3,950" id44 -->
</div>
<!-- end id44 -->

<!-- npu="910b,A3" id41 -->
<a class="method_anchor" id="torch_library_Library_fallback"></a>

> <font size="3">fallback()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.Library.fallback](https://docs.pytorch.org/docs/2.15/library.html#torch.library.Library.fallback)

**Support Status**:
<!-- end id41 -->

<!-- npu="910b" id29 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id29 -->
<!-- npu="A3" id30 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id30 -->

<!-- npu="910b,A3" id42 -->
</div>
<!-- end id42 -->

<!-- npu="910b,A3,950" id39 -->
<a class="method_anchor" id="torch_library_Library_impl"></a>

> <font size="3">impl()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.Library.impl](https://docs.pytorch.org/docs/2.15/library.html#torch.library.Library.impl)

**Support Status**:
<!-- end id39 -->

<!-- npu="910b" id31 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id31 -->
<!-- npu="A3" id32 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id32 -->
<!-- npu="950" id37 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id37 -->

<!-- npu="910b,A3,950" id40 -->
</div>
<!-- end id40 -->

</div>

### torch.library.define

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.define](https://docs.pytorch.org/docs/2.15/library.html#torch.library.define)

**Support Status**:

<!-- npu="910b" id5 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id5 -->
<!-- npu="A3" id6 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id6 -->

</div>

### torch.library.impl

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.impl](https://docs.pytorch.org/docs/2.15/library.html#torch.library.impl)

**Support Status**:

<!-- npu="910b" id9 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id9 -->
<!-- npu="A3" id10 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id10 -->

<!-- npu="950" id38 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id38 -->

</div>

### torch.library.fallthrough_kernel

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.fallthrough_kernel](https://docs.pytorch.org/docs/2.15/library.html#torch.library.fallthrough_kernel)

**Support Status**:

<!-- npu="910b" id33 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id33 -->
<!-- npu="A3" id34 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id34 -->

</div>
