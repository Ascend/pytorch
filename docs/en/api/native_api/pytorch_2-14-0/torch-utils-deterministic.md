# torch.utils.deterministic

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - The scope of this support list is based on the [PyTorch Native Documentation](https://pytorch.org/docs/2.14/). APIs not listed in the native documentation are not covered by this list. APIs that exist in the native documentation but are not included in this list have not been verified yet; use them with caution. We will update the document once verification is complete.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://pytorch.org/docs/2.14/deterministic.html).

<div style="display:none;">

## &#8203;torch.utils.deterministic

</div>

### torch.utils.deterministic.fill_uninitialized_memory

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.deterministic.fill_uninitialized_memory](https://pytorch.org/docs/2.14/deterministic.html#torch.utils.deterministic.fill_uninitialized_memory)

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

**Constraints & Notes**: When reading `torch.utils.deterministic.fill_uninitialized_memory`, the default value in PyTorch is True, but the device filling switch of TorchNPU is disabled by default. To enable filling on NPU, call `torch.use_deterministic_algorithms(True)` and explicitly set `torch.utils.deterministic.fill_uninitialized_memory = True`.

</div>
