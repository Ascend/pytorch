# torch.library

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - This support list is based on the [PyTorch Community Documentation](https://pytorch.org/docs/2.11/). Interfaces not listed in the community documentation are outside the scope of this list; APIs that exist in the community documentation but are not included in this list have not been verified. Use them with caution. We will update the document after verification is complete.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://pytorch.org/docs/2.11/library.html).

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

**Native Documentation**: [torch.library.opcheck](https://pytorch.org/docs/2.11/library.html#torch.library.opcheck)

**Support Status**:

<!-- npu="910b" id18 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id18 -->
<!-- npu="A3" id19 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id19 -->
<!-- npu="950" id20 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id20 -->

</div>

## Creating new custom ops in Python

### torch.library.custom_op

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.custom_op](https://pytorch.org/docs/2.11/library.html#torch.library.custom_op)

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

## Extending custom ops (created from Python or C++)

### torch.library.register_kernel

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.register_kernel](https://pytorch.org/docs/2.11/library.html#torch.library.register_kernel)

**Support Status**:

<!-- npu="910b" id27 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id27 -->
<!-- npu="A3" id28 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id28 -->
<!-- npu="950" id29 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id29 -->

</div>

### torch.library.register_autograd

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.register_autograd](https://pytorch.org/docs/2.11/library.html#torch.library.register_autograd)

**Support Status**:

<!-- npu="910b" id21 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id21 -->
<!-- npu="A3" id22 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id22 -->
<!-- npu="950" id23 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id23 -->

</div>

### torch.library.register_fake

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.register_fake](https://pytorch.org/docs/2.11/library.html#torch.library.register_fake)

**Support Status**:

<!-- npu="910b" id24 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id24 -->
<!-- npu="A3" id25 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id25 -->
<!-- npu="950" id26 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id26 -->

</div>

### torch.library.register_vmap

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.register_vmap](https://pytorch.org/docs/2.11/library.html#torch.library.register_vmap)

**Support Status**:

<!-- npu="910b" id32 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id32 -->
<!-- npu="A3" id33 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id33 -->
<!-- npu="950" id34 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id34 -->

</div>

### torch.library.get_ctx

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.get_ctx](https://pytorch.org/docs/2.11/library.html#torch.library.get_ctx)

**Support Status**:

<!-- npu="910b" id9 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id9 -->
<!-- npu="A3" id10 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id10 -->
<!-- npu="950" id11 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id11 -->

</div>

### torch.library.register_torch_dispatch

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.register_torch_dispatch](https://pytorch.org/docs/2.11/library.html#torch.library.register_torch_dispatch)

**Support Status**:

<!-- npu="910b" id30 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id30 -->
<!-- npu="A3" id31 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id31 -->

</div>

### torch.library.infer_schema

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.infer_schema](https://pytorch.org/docs/2.11/library.html#torch.library.infer_schema)

**Support Status**:

<!-- npu="910b" id16 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id16 -->
<!-- npu="A3" id17 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id17 -->

</div>

## Low-level APIs

### <code><i>class</i></code> torch.library.Library

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.Library](https://pytorch.org/docs/2.11/library.html#torch.library.Library)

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

<!-- npu="910b,A3,950" id50 -->
<a class="method_anchor" id="torch_library_Library_define"></a>

> <font size="3">define()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.Library.define](https://pytorch.org/docs/2.11/library.html#torch.library.Library.define)

**Support Status**:
<!-- end id50 -->

<!-- npu="910b" id35 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id35 -->
<!-- npu="A3" id36 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id36 -->
<!-- npu="950" id37 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id37 -->

<!-- npu="910b,A3,950" id51 -->
</div>
<!-- end id51 -->

<!-- npu="910b,A3" id48 -->
<a class="method_anchor" id="torch_library_Library_fallback"></a>

> <font size="3">fallback()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.Library.fallback](https://pytorch.org/docs/2.11/library.html#torch.library.Library.fallback)

**Support Status**:
<!-- end id48 -->

<!-- npu="910b" id38 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id38 -->
<!-- npu="A3" id39 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id39 -->

<!-- npu="910b,A3" id49 -->
</div>
<!-- end id49 -->

<!-- npu="910b,A3,950" id46 -->
<a class="method_anchor" id="torch_library_Library_impl"></a>

> <font size="3">impl()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.Library.impl](https://pytorch.org/docs/2.11/library.html#torch.library.Library.impl)

**Support Status**:
<!-- end id46 -->

<!-- npu="910b" id40 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id40 -->
<!-- npu="A3" id41 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id41 -->
<!-- npu="950" id42 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id42 -->

<!-- npu="910b,A3,950" id47 -->
</div>
<!-- end id47 -->

</div>

### torch.library.define

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.define](https://pytorch.org/docs/2.11/library.html#torch.library.define)

**Support Status**:

<!-- npu="910b" id7 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id7 -->
<!-- npu="A3" id8 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id8 -->

</div>

### torch.library.impl

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.impl](https://pytorch.org/docs/2.11/library.html#torch.library.impl)

**Support Status**:

<!-- npu="910b" id12 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id12 -->
<!-- npu="A3" id13 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id13 -->

<!-- npu="950" id45 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id45 -->

</div>

### torch.library.fallthrough_kernel

<div style="margin-left: 2em">

**Native Documentation**: [torch.library.fallthrough_kernel](https://pytorch.org/docs/2.11/library.html#torch.library.fallthrough_kernel)

**Support Status**:

<!-- npu="910b" id43 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id43 -->
<!-- npu="A3" id44 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id44 -->

</div>
