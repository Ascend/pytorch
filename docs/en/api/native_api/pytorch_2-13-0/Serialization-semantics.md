# Serialization semantics

> [!NOTE]
>
> - In the **Product Support** of an API, ✔ indicates that the API supports running on the corresponding hardware environment, and ✘ indicates that it does not currently support running on it.
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - The scope of this support list is subject to the [PyTorch Community Documentation](https://pytorch.org/docs/2.13/). APIs not listed in the community documentation are outside the scope of this list. APIs that exist in the community documentation but are not included in this list have not been verified yet. Use them with caution. We will update the document after verification is complete.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://pytorch.org/docs/2.13/notes/serialization.html).

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>Contents</b></font></div>

- [Utility functions](#utility-functions)

</div>

<div style="display:none;">

## &#8203;Serialization semantics

</div>

## Utility functions

### torch.serialization.set_default_mmap_options

<div style="margin-left: 2em">

**Native Documentation**: [torch.serialization.set_default_mmap_options](https://pytorch.org/docs/2.13/notes/serialization.html#torch.serialization.set_default_mmap_options)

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

### torch.serialization.clear_safe_globals

<div style="margin-left: 2em">

**Native Documentation**: [torch.serialization.clear_safe_globals](https://pytorch.org/docs/2.13/notes/serialization.html#torch.serialization.clear_safe_globals)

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

### <code><i>class</i></code> torch.serialization.skip_data

<div style="margin-left: 2em">

**Native Documentation**: [torch.serialization.skip_data](https://pytorch.org/docs/2.13/notes/serialization.html#torch.serialization.skip_data)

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
