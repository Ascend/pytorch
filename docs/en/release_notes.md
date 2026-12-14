# Release Notes

## Key Features

- Supports the alltoallvc communication operator, optimizing alltoall communication performance.
- Supports initializing the communicator through hierarchical link establishment, with optimized performance.
- Supports automatic operator fusion in Inductor based on Ascend C IR.
- Inherits DeviceAllocator and supports enabling accelerator memory and graph-related APIs in Eager mode.
- Starting from this version, the Torch-MLIR compiler in the Inductor backend is deprecated, which affects "Torch.compile" and "Environment Variables". For details, refer to [Related Documents for This Version](#related-documents-for-this-version).
- Starting from this version, the compilation optimization features provided by the Bisheng compiler are deprecated and can be replaced with [Clang](../en/installation_guide/references/building_with_clang.md).

## Version Compatibility Notes

### Product Version Information

<table><tbody><tr id="row135479428341"><th class="firstcol" valign="top" width="26.25%" id="mcps1.1.3.1.1"><p id="p125478428345">Product Name</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers="mcps1.1.3.1.1 "><p id="p3547142103415"><span id="ph4778145519911">TorchNPU</span></p>
</td>
</tr>
<tr id="row11547114203412"><th class="firstcol" valign="top" width="26.25%" id="mcps1.1.3.2.1"><p id="p17547142103418">Product Version</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers="mcps1.1.3.2.1 "><p id="p2547184216342"><span id="ph1414342615376">26.2.0</span></p>
</td>
</tr>
<tr id="row854711422349"><th class="firstcol" valign="top" width="26.25%" id="mcps1.1.3.3.1"><p id="p354754216341">Version Type</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers="mcps1.1.3.3.1 "><p id="p2547114214349">Official Version</p>
</td>
</tr>
<tr id="row754461214611"><th class="firstcol" valign="top" width="26.25%" id="mcps1.1.3.4.1"><p id="p155445122062">Release Date</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers="mcps1.1.3.4.1 "><p id="p135443128613">October 2026</p>
</td>
</tr>
<tr id="row954744243418"><th class="firstcol" valign="top" width="26.25%" id="mcps1.1.3.5.1"><p id="p15471742193419">Maintenance Period</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers="mcps1.1.3.5.1 "><p id="p1154734212344">Refer to <a href="https://gitcode.com/Ascend/pytorch/blob/v2.14.0-26.2.0/SUPPORT.md">Branch Maintenance Policy</a></p>
</td>
</tr>
</tbody>
</table>

### Version Compatibility Notes for Related Products

The version compatibility table of firmware and drivers is related to all Ascend hardware and CANN versions. For specific selection, refer to [CANN Version Notes](https://gitcode.com/cann/release-management/blob/master/9.2.0/release-notes.md).

To expand TorchNPU capabilities, for the version requirements of the self-developed plugins provided by Ascend, refer to [Compatible Software Libraries](./user_guide/libraries.md).

TorchNPU code branch names follow the naming rule **\{PyTorch version\}-\{TorchNPU version\}**, where the former is the PyTorch version matched by TorchNPU. The detailed matching is shown in the following table:

|TorchNPU Code Branch Name|PyTorch Version|TorchNPU Version|TorchNPU Installation Package Version|CANN Version|Python Version|Triton-Ascend Version|
|--|--|--|--|--|--|--|
|v2.7.1-26.2.0|2.7.1|26.2.0|2.7.1.post11|9.2.0|Python3.9.*x*, Python3.10.*x*, Python3.11.*x*, Python3.12.*x*, Python3.13.*x*|v3.2.2 (In the AArch64 architecture, installing Triton-Ascend in the Python3.9.*x* environment is not supported)|
|v2.9.0-26.2.0|2.9.0|26.2.0|2.9.0.post9|9.2.0|Python3.10.*x*, Python3.11.*x*, Python3.12.*x*, Python3.13.*x*, Python3.14.*x*|No compatible version|
|v2.10.0-26.2.0|2.10.0|26.2.0|2.10.0.post7|9.2.0|Python3.10.*x*, Python3.11.*x*, Python3.12.*x*, Python3.13.*x*, Python3.14.*x*|v3.6.0 (Installing Triton-Ascend in the Python3.14.*x* environment is not supported)|
|v2.11.0-26.2.0|2.11.0|26.2.0|2.11.0.post3|9.2.0|Python3.10.*x*, Python3.11.*x*, Python3.12.*x*, Python3.13.*x*, Python3.14.*x*|No compatible version|
|v2.12.0-26.2.0|2.12.0|26.2.0|2.12.0.post3|9.2.0|Python3.10.*x*, Python3.11.*x*, Python3.12.*x*, Python3.13.*x*, Python3.14.*x*|No compatible version|
|v2.13.0-26.2.0|2.13.0|26.2.0|2.13.0|9.2.0|Python3.10.*x*, Python3.11.*x*, Python3.12.*x*, Python3.13.*x*, Python3.14.*x*|v3.6.0 (Installing Triton-Ascend in the Python3.14.*x* environment is not supported)|
|v2.14.0-26.2.0|2.14.0|26.2.0|2.14.0|9.2.0|Python3.10.*x*, Python3.11.*x*, Python3.12.*x*, Python3.13.*x*, Python3.14.*x*|No compatible version|

## Version Compatibility Description

> [!NOTE]
>
> In the table, "Y" means compatible.

<p style="display:none">
<style type="text/css">
.tg  {border-collapse:collapse;border-spacing:0;}
.tg .tg-rhr9{font-weight:bold;text-align:center;vertical-align:middle}
.tg .tg-baqh{text-align:center;vertical-align:top}
.tg .tg-c3ow{border-color:inherit;text-align:center;vertical-align:top}
.tg .tg-amwm{font-weight:bold;text-align:center;vertical-align:top}
</style>
</p>
<table class="tg"><thead>
  <tr>
    <th class="tg-rhr9" rowspan="2">TorchNPU</th>
    <th class="tg-amwm" colspan="4">CANN Version</th>
  </tr>
  <tr>
    <th class="tg-c3ow">8.5.0</th>
    <th class="tg-c3ow">9.0.X</th>
    <th class="tg-c3ow">9.1.X</th>
    <th class="tg-c3ow">9.2.X</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-c3ow">7.3.0</td>
    <td class="tg-c3ow">Y</td>
    <td class="tg-c3ow">Y</td>
    <td class="tg-c3ow">Y</td>
    <td class="tg-c3ow">Y</td>
  </tr>
  <tr>
    <td class="tg-baqh">26.0.X</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
  </tr>
    <tr>
    <td class="tg-baqh">26.1.X</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
  </tr>
  <tr>
    <td class="tg-baqh">26.2.X</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
  </tr>
</tbody>
</table>

## Update Description

### New Features

<table>
  <thead align="left">
    <tr>
      <th>Component</th>
      <th>Feature</th>
      <th>Feature Description</th>
      <th style="width: 300px; white-space: normal;">Adaptation Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="19">TorchNPU</td>
      <td>DTensor completion.</td>
      <td>Full coverage of math ops sharding policies; adds the linspace factory function on DeviceMesh.</td>
      <td style="width: 300px; white-space: normal;">Added adaptation for PyTorch 2.14.0</td>
    </tr>
    <tr>
      <td>c10d architecture standardization.</td>
      <td>The backend discovery mechanism is refactored to Python entrypoints dynamic registration.</td>
      <td style="width: 300px; white-space: normal;">Added adaptation for PyTorch 2.14.0</td>
    </tr>
    <tr>
      <td>Communication fault tolerance.</td>
      <td>NCCL2 adds the reconfigure capability, supporting communicator reconstruction for fault recovery.</td>
      <td style="width: 300px; white-space: normal;">Added adaptation for PyTorch 2.14.0</td>
    </tr>
    <tr>
      <td>Compilation configuration simplification.</td>
      <td>Supports globally setting the default compile backend.</td>
      <td style="width: 300px; white-space: normal;">Added adaptation for PyTorch 2.14.0</td>
    </tr>
    <tr>
      <td>Operator coverage extension.</td>
      <td>uniform enters the compiler decomposition path; adds shallow_copy_data_ to support cross-device tensor.data= assignment (the full stack from Dynamo to Inductor).</td>
      <td style="width: 300px; white-space: normal;">Added adaptation for PyTorch 2.14.0</td>
    </tr>
    <tr>
      <td>Enhanced sharding flexibility of FSDP2.</td>
      <td>Supports independent sharding of each parameter on different DeviceMesh instances; fully_shard can explicitly declare the data parallel dimension on the SPMD mesh through DataParallelMeshDims.</td>
      <td style="width: 300px; white-space: normal;">Added adaptation for PyTorch 2.13.0 and later versions</td>
    </tr>
    <tr>
      <td>FSDP2 chunked loss.</td>
      <td>Forward computation of the norm/head part, reducing the peak device memory for large model training.</td>
      <td style="width: 300px; white-space: normal;">Added adaptation for PyTorch 2.13.0 and later versions</td>
    </tr>
    <tr>
      <td>Quantization support extension.</td>
      <td>The AOTInductor C shim layer supports MXFP4.</td>
      <td style="width: 300px; white-space: normal;">Added adaptation for PyTorch 2.13.0 and later versions</td>
    </tr>
    <tr>
      <td>Recompilation control.</td>
      <td>Adds recompile_limit to limit the number of recompilations of a single function at the call level.</td>
      <td style="width: 300px; white-space: normal;">Added adaptation for PyTorch 2.13.0 and later versions</td>
    </tr>
    <tr>
      <td>Operator coverage extension.</td>
      <td>In-place custom operators support compile; movedim of the scan output dimension; BatchLinearLHSFusion recognizes more linear calls.</td>
      <td style="width: 300px; white-space: normal;">Added adaptation for PyTorch 2.13.0 and later versions</td>
    </tr>
    <tr>
      <td>Mempool community feature follow-up.</td>
      <td>The architecture follows the community mainline, fixes the device memory leak issue, supports a separate ID control mechanism, and completes the newly added community features.</td>
      <td style="width: 300px; white-space: normal;">Added adaptation for PyTorch 2.13.0 and later versions</td>
    </tr>
    <tr>
      <td>Eager mode APIs support torch.accelerator.</td>
      <td>Inherits DeviceAllocator and supports enabling accelerator memory and graph-related APIs in Eager mode.</td>
      <td style="width: 300px; white-space: normal;">Added adaptation for PyTorch 2.13.0 and later versions</td>
    </tr>
    <tr>
      <td>torch.bitwise_right_shift and torch.bitwise_left_shift support the NPU.</td>
      <td>torch.bitwise_right_shift and torch.bitwise_left_shift support computation on the NPU, avoiding fallback to the CPU.</td>
      <td style="width: 300px; white-space: normal;">Compatible with PyTorch 2.12.0 and later versions</td>
    </tr>
    <tr>
      <td>Supports the Inductor Ascend C backend.</td>
      <td>Supports automatic operator fusion in Inductor based on Ascend C IR.</td>
      <td style="width: 300px; white-space: normal;">Compatible with PyTorch 2.11.0 and later versions</td>
    </tr>
      <tr>
      <td>Memory optimization configuration standardization.</td>
      <td>Refactors the memory configuration items, reuses common community configurations and implements them through a registration mechanism; supports dynamic configuration through the PYTORCH_ALLOC_CONF environment variable.</td>
      <td style="width: 300px; white-space: normal;">Compatible with PyTorch 2.10.0 and later versions</td>
    </tr>
    <tr>
      <td>Supports the alltoallvc communication operator.</td>
      <td>Supports the alltoallvc communication operator, optimizing alltoall communication performance.</td>
      <td style="width: 300px; white-space: normal;">&#8226; Compatible with PyTorch 2.7.1<br>&#8226; Compatible with PyTorch 2.9.0 and later versions</td>
    </tr>
    <tr>
      <td>The communicator supports initialization through hierarchical link establishment.</td>
      <td>Supports initializing the communicator through hierarchical link establishment, with optimized performance.</td>
      <td style="width: 300px; white-space: normal;">&#8226; Compatible with PyTorch 2.7.1<br>&#8226; Compatible with PyTorch 2.9.0 and later versions</td>
    </tr>
    <tr>
      <td>Communication operators support symmetric memory.</td>
      <td>Supports memory window registration; key communication operators support symmetric memory, improving data transmission efficiency.</td>
      <td style="width: 300px; white-space: normal;">&#8226; Compatible with PyTorch 2.7.1<br>&#8226; Compatible with PyTorch 2.9.0 and later versions</td>
    </tr>
    <tr>
      <td>Supports Batch consistency configuration.</td>
      <td>The torch_npu.npu.set_deterministic_level(level) API adds the enum value 3, used to specify Batch-level consistency; the current level is returned through the get API. Both deterministic computation and Batch consistency support dynamic configuration.</td>
      <td style="width: 300px; white-space: normal;">&#8226; Compatible with PyTorch 2.7.1<br>&#8226; Compatible with PyTorch 2.9.0 and later versions</td>
    </tr>
  </tbody>
</table>

### Key Feature Changes

This version inherits all features of version 26.1.X of this product.

### API Change Description

The API change description in this section covers added, modified, deprecated, and deleted APIs. API changes only reflect modifications at the code level and do not include optimizations or improvements to the document itself in terms of language, format, links, and so on.

- Added: indicates APIs added in this version.
- Modified: indicates that the API has been modified compared with the previous version.
- Deprecated: indicates that the API stops evolving from the version in which the deprecation is announced and may be removed one year after the announcement.
- Deleted: indicates that the API has been removed in this version.

**Table 1** TorchNPU API Change Summary

<table>
  <thead align="left">
    <tr>
      <th class="cellrowborder" valign="top" width="11.53%" id="mcps1.2.6.1.1">Changed Version</th>
      <th class="cellrowborder" valign="top" width="37.68%" id="mcps1.2.6.1.2">Class Name/API Prototype</th>
      <th class="cellrowborder" valign="top" width="15.22%" id="mcps1.2.6.1.3">Class/API Category</th>
      <th class="cellrowborder" valign="top" width="15.32%" id="mcps1.2.6.1.4">Change Category</th>
      <th class="cellrowborder" valign="top" width="20.25%" id="mcps1.2.6.1.5">Change Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="cellrowborder" rowspan="216" valign="top" width="11.53%" headers="mcps1.2.6.1.1">v2.7.1</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.batch_norm_reduce</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.0.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.distributed.all_to_all_vc</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_add_quant_gmm_</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.1.0</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_add_rms_norm_cast</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.0.0</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_add_rms_norm_dynamic_mx_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.1.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_add_rms_norm_v2</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.0.0</td>
    </tr> 
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_all_gather_quant_mm</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr> 
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_all_to_all_quant_matmul</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_anti_mx_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.2.0</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_apply_adam_w</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_dual_level_quant_matmul</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.1.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_dynamic_block_mx_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.1.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_dynamic_mx_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.1.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_dynamic_mx_quant_with_dual_axis</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.1.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_fused_cross_entropy_loss_with_max_sum</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.0.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_fused_linear_cross_entropy_loss_with_max_sum_backward</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.0.0</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_fused_linear_online_max_sum</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.0.0</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_fused_matmul</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_fusion_attention_v2</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_gelu_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.1.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_grouped_dynamic_mx_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.1.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_grouped_matmul_add</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_grouped_matmul_add_</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_grouped_matmul_swiglu_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_kronecker_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_kv_rmsnorm_rope_cache_v2</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.0.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_moe_token_permute</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.2.0</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_moe_token_permute_with_routing_map</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">&#8226; On <term>Atlas A2 training products</term>/<term>Atlas A3 training products</term>, depends on CANN 8.5.0 and later versions<br>&#8226; On <term>Ascend 950PR&950DT products</term>, depends on CANN 9.2.0</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_moe_token_unpermute</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.2.0</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_moe_token_unpermute_with_routing_map</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">&#8226; On <term>Atlas A2 training products</term>/<term>Atlas A3 training products</term>, depends on CANN 8.5.0 and later versions<br>&#8226; On <term>Ascend 950PR&950DT products</term>, depends on CANN 9.2.0</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_quant_gmm_alltoallv</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_quant_matmul_all_to_all</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_quant_mm_reduce_scatter</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>   
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_rms_norm_dynamic_mx_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.1.0 and later versions</td>
    </tr> 
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_rms_norm_quant_v2</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.1.0 and later versions</td>
    </tr> 
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_scatter_pa_cache</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.0.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_swiglu_mx_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.0.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_weight_quant_preprocess</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.2.0</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.get_task_queue_enable</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.set_task_queue_enable</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Added</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.NPUPluggableAllocator</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.change_current_allocator</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.distributed.reduce_scatter_tensor_uneven</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.empty_with_swapped_memory</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.erase_stream</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch.npu.get_device_limit</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch.npu.get_stream_limit</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.matmul_checksum</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.ExternalEvent</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.SyncLaunchStream</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.aclnn.allow_hf32</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.are_compatible_impl_enabled</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.conv.allow_hf32</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.empty_virt_addr_cache</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.graph_task_group_begin</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.graph_task_group_end</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.graph_task_update_begin</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.graph_task_update_end</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.host_empty_cache</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.matmul.allow_hf32</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.matmul.cube_math_type</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.mstx.mark</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.mstx.mstx_range</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.mstx.range_end</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.mstx.range_start</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.mstx</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.set_deterministic_level</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.set_op_timeout_ms</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.use_compatible_impl</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_add_rms_norm_dynamic_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.0.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_add_rms_norm_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.0.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_all_gather_base_mm</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_alltoallv_gmm</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_anti_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_block_sparse_attention</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_chunk_gated_delta_rule</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.2.0</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_clipped_swiglu</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_convert_weight_to_int4pack</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_dense_lightning_indexer_grad_kl_loss</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_dense_lightning_indexer_softmax_lse</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_dequant_swiglu_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_dynamic_block_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_dynamic_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_dynamic_quant_asymmetric</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_fast_gelu</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_fused_infer_attention_score</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_fused_infer_attention_score_v2</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_gelu</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_gmm_alltoallv</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_group_norm_silu</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_group_norm_swish</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_grouped_matmul</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_grouped_matmul_finalize_routing</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_interleave_rope</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_kv_quant_sparse_flash_attention</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.2.0</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_kv_rmsnorm_rope_cache</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.0.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_mm_all_reduce_base</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_mm_reduce_scatter_base</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_moe_compute_expert_tokens</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_moe_distribute_combine</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_moe_distribute_combine_add_rms_norm</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_moe_distribute_combine_v2</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_moe_distribute_dispatch</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_moe_distribute_dispatch_v2</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_moe_finalize_routing</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 8.5.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_moe_gating_top_k</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 8.5.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_moe_gating_top_k_softmax</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_moe_init_routing</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 8.5.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_moe_init_routing_v2</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 8.5.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_moe_update_expert</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_mrope</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.NpuGraphOpHandler</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_quant_matmul</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_quant_scatter</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_quant_scatter_</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_quantize</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_recurrent_gated_delta_rule</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.0.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_rotary_mul</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_rotate_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.2.0</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_scatter_nd_update</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_scatter_nd_update_</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_scatter_pa_kv_cache</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_sim_exponential_</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.1.0 and later versions</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_sparse_lightning_indexer_grad_kl_loss</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_trans_quant_param</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_transpose_batchmatmul</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_weight_quant_batchmatmul</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.optim.NpuFusedAdadelta</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.optim.NpuFusedAdam</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.optim.NpuFusedAdamP</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.optim.NpuFusedAdamW</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.optim.NpuFusedBertAdam</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.optim.NpuFusedLamb</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.optim.NpuFusedOptimizerBase</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.optim.NpuFusedRMSprop</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.optim.NpuFusedRMSpropTF</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.optim.NpuFusedSGD</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.AiCMetrics</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.ExportType</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.ProfilerAction</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.ProfilerActivity</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.ProfilerLevel</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler._ExperimentalConfig</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler._KinetoProfile</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.dynamic_profile.init</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.dynamic_profile.start</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.dynamic_profile.step</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.profile.disable_profiler_in_child_thread</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.profile.enable_profiler_in_child_thread</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.profile</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.profiler.analyse</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.schedule</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.supported_activities</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.supported_ai_core_metrics</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.supported_export_type</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.profiler.supported_profiler_level</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch.npu.reset_stream_limit</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.scatter_update</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.scatter_update_</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch.npu.set_device_limit</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch.npu.set_stream_limit</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>    
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.utils.get_cann_version</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr> 
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.utils.reset_thread_affinity</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr> 
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.utils.set_thread_affinity</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr> 
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch.distributed.ProcessGroupHCCL</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr> 
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch.distributed.is_hccl_available</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr> 
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu._npu_dropout</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr> 
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.distributed.all_gather_into_tensor_uneven</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr> 
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.distributed.reinit_process_group</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr> 
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.jit.optimize</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr> 
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.aclnn.version</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr> 
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.check_uce_in_memory</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr> 
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.clear_npu_overflow_flag</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.config.allow_internal_format</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.get_amp_supported_dtype</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.get_autocast_dtype</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.get_mm_bmm_format_nd</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.is_autocast_enabled</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.is_jit_compile_false</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.restart_device</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.set_aoe</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.set_autocast_dtype</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.set_autocast_enabled</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.set_mm_bmm_format_nd</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.stop_device</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.stress_detect</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.utils.is_support_inf_nan</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.utils.npu_check_overflow</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_deformable_conv2d</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_linear</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_rms_norm</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.0.0 and later versions</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_swiglu</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.utils.FlopsCounter</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.utils.get_part_combined_tensor</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.utils.is_combined_tensor_valid</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.utils.npu_combine_tensors</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.utils.save_async</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_add_rms_norm</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.0.0 and later versions</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_fusion_attention</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_cross_entropy_loss</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_grouped_matmul_swiglu_quant_v2</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.2.0</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_rms_norm_quant</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Depends on CANN 9.0.0 and later versions</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_format_cast</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_format_cast_</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_lightning_indexer</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.set_compile_mode</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.enable_deterministic_with_backward</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.disable_deterministic_with_backward</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.Event().recorded_time()</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.ExternalEvent().record()</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.ExternalEvent().reset()</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu.ExternalEvent().wait()</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_matmul_all_to_all</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_attention_update</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_all_to_all_matmul</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
   <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">torch_npu.npu_scaled_masked_softmax</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.2">Custom API</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.3">Modified</td>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.4">Does not depend on a specific CANN version</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">v2.9.0</td>
      <td class="cellrowborder" colspan="4" valign="top" headers="mcps1.2.6.1.2 mcps1.2.6.1.3 mcps1.2.6.1.4 mcps1.2.6.1.5">The changes are the same as those in v2.7.1.</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">v2.10.0</td>
      <td class="cellrowborder" colspan="4" valign="top" headers="mcps1.2.6.1.2 mcps1.2.6.1.3 mcps1.2.6.1.4 mcps1.2.6.1.5">The changes are the same as those in v2.7.1.</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">v2.11.0</td>
      <td class="cellrowborder" colspan="4" valign="top" headers="mcps1.2.6.1.2 mcps1.2.6.1.3 mcps1.2.6.1.4 mcps1.2.6.1.5">The changes are the same as those in v2.7.1.</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">v2.12.0</td>
      <td class="cellrowborder" colspan="4" valign="top" headers="mcps1.2.6.1.2 mcps1.2.6.1.3 mcps1.2.6.1.4 mcps1.2.6.1.5">The changes are the same as those in v2.7.1.</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">v2.13.0</td>
      <td class="cellrowborder" colspan="4" valign="top" headers="mcps1.2.6.1.2 mcps1.2.6.1.3 mcps1.2.6.1.4 mcps1.2.6.1.5">The changes are the same as those in v2.7.1.</td>
    </tr>
    <tr>
      <td class="cellrowborder" valign="top" headers="mcps1.2.6.1.1">v2.14.0</td>
      <td class="cellrowborder" colspan="4" valign="top" headers="mcps1.2.6.1.2 mcps1.2.6.1.3 mcps1.2.6.1.4 mcps1.2.6.1.5">The changes are the same as those in v2.7.1.</td>
    </tr>
  </tbody>
</table>

> [!NOTE]
>
> TorchNPU adds support for some APIs and features. For details, refer to the [Custom API](https://gitcode.com/Ascend/op-plugin/blob/26.2.0/docs/en/custom_APIs/overview.md) or the Native API.

### Resolved Issues

<table><tbody><tr id="row098217197105"><th class="firstcol" valign="top" width="14.469999999999999%" id="mcps1.1.3.1.1"><p id="p109824198109">Issue Description</p>
</th>
<td class="cellrowborder" valign="top" width="85.53%" headers="mcps1.1.3.1.1 "><p id="p9982131912103"><strong id="b59839199105">Symptom</strong>: Enabling the multi_stream_lazy_reclaim feature causes random Core Dump.</p>
<p id="p15983141916104"><strong id="b1598312196108">Impact</strong>: The multi_stream_lazy_reclaim feature is unavailable.</p>
</td>
</tr>
<tr id="row1298311191102"><th class="firstcol" valign="top" width="14.469999999999999%" id="mcps1.1.3.2.1"><p id="p109831119201013">Severity Level</p>
</th>
<td class="cellrowborder" valign="top" width="85.53%" headers="mcps1.1.3.2.1 "><p id="p18983019161017">Critical</p>
</td>
</tr>
<tr id="row598371901017"><th class="firstcol" valign="top" width="14.469999999999999%" id="mcps1.1.3.3.1"><p id="p19833192101">Root Cause Analysis</p>
</th>
<td class="cellrowborder" valign="top" width="85.53%" headers="mcps1.1.3.3.1 "><p id="p1798319199103">In specific scenarios, free_block() in process_events() calls try_merge_blocks(), which may release in advance the params.block that has been taken out by get_free_block() but has not yet been marked as allocated. As a result, subsequent code accesses the released memory (Use-After-Free), triggering Core Dump.</p>
</td>
</tr>
<tr id="row1298318191109"><th class="firstcol" valign="top" width="14.469999999999999%" id="mcps1.1.3.4.1"><p id="p1798321961013">Solution</p>
</th>
<td class="cellrowborder" valign="top" width="85.53%" headers="mcps1.1.3.4.1 "><p id="p119831219181019">1. After get_free_block returns a Block, immediately mark its state as allocated.<br>2. Move the logic of checking sum > kLazyQuerySize in process_events forward to be executed before the get_free_block call.</p>
</td>
</tr>
<tr id="row1198341919103"><th class="firstcol" valign="top" width="14.469999999999999%" id="mcps1.1.3.5.1"><p id="p9983219181017">Impact of the Change</p>
</th>
<td class="cellrowborder" valign="top" width="85.53%" headers="mcps1.1.3.5.1 "><p id="p15983119101017">After the fix, the feature works normally, and the Core Dump issue is resolved.</p>
</td>
</tr>
</tbody>
</table>

### Known Issues

None

## Upgrade Impact

### Impact on the Existing System During Upgrade

- Impact on services

    Service interruption may occur during the software version upgrade.

- Impact on network communication

    No impact on communication.

### Impact on the Existing System After Upgrade

None

## Related Documents for This Version

|Document Name|Description|Update Description|
|---|---|---|
|[Installation Guide](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download)|Describes how to install the PyTorch framework training environment on Ascend devices, as well as operations such as upgrade and uninstallation.|&#8226; Added adaptation for PyTorch 2.13.0 and PyTorch 2.14.0.<br>&#8226; Added documents about compilation acceleration and compiling with Clang.|
|[TorchNPU Overview](../en/user_guide/product_overview.md)|The TorchNPU plugin is a deep learning adaptation framework based on Ascend. It enables the Ascend NPU to support the PyTorch framework and provides PyTorch framework users with the powerful computing power of Ascend AI processors.|No updates. |
|[Quick Start](../en/user_guide/quick_start.md)|Provides a simple model migration example that uses the simplest automatic migration method to help users quickly experience the process of migrating GPU model scripts to the Ascend NPU.|Optimized the Quick Start document.|
|[Torch.compile](../en/user_guide/torch_compile/overview.md)|Significantly accelerates model training and inference tasks through the approach of "dynamic graph capture + static graph optimization + efficient code generation".|&#8226; Added the Ascend C compiler to the Inductor backend.<br>&#8226; Added links to the official PyTorch reference documents.<br>&#8226; Deleted content about the Torch-MLIR compiler in the Inductor section|
|[Compatible Software Libraries](./user_guide/libraries.md)|Compatible software libraries that extend the capabilities of TorchNPU.|Added the Triton-Ascend component.|
|[Troubleshooting](../en/user_guide/troubleshooting/troubleshooting_process.md)|Uses various abnormal fault phenomena that developers may encounter during inference and training as the entry point, and provides self-service problem locating and handling methods to help developers quickly locate and resolve faults.|No updates|
|Native API|Describes the support of the native APIs of PyTorch 2.12.0/2.11.0/2.10.0/2.9.0/2.7.1 on Ascend devices.|&#8226; Added the native API support lists for PyTorch 2.13.0 and PyTorch 2.14.0.<br>&#8226; The content format is aligned with the PyTorch community. |
|[Custom API](https://gitcode.com/Ascend/op-plugin/blob/26.2.0/docs/en/custom_APIs/overview.md)|Provides function prototypes, function descriptions, parameter descriptions, and usage examples of TorchNPU custom APIs.|&#8226; Added adaptation for PyTorch 2.13.0 and PyTorch 2.14.0.<br>&#8226; For specific API changes, refer to [API Change Description](#api-change-description).|
|[Environment Variables](../en/api/environment_variable/env_variable_list.md)|Environment variables that can be used during TorchNPU training and online inference.|&#8226; Added the PyTorch environment variable comparison table.<br>&#8226; Adjusted some directory structures.<br>&#8226; Deleted content about the Torch-MLIR compiler in the TORCHINDUCTOR_NPU_BACKEND section.<br>&#8226; Deleted content about the Torch-MLIR compiler in the (beta) INDUCTOR_ASCEND_CHECK_ACCURACY section.<br>&#8226; Removed the TORCHINDUCTOR_USE_AKG section.<br>&#8226; Removed the NPU_INDUCTOR_FALLBACK_LIST section.<br>&#8226; Removed the (beta) TORCHINDUCTOR_ENABLE_MFUSION section.|
|[Memory Management](../en/developer_notes/memory_management/memory_resource_overview.md)|TorchNPU has built a complete system in memory management, which deeply integrates the native memory management mechanism of PyTorch and provides multiple unique optimization capabilities for the hardware features of the Ascend NPU.|The content is independent and optimized.|
|[Distributed](../en/developer_notes/distributed/distributed_overview.md)|The core features supported, covering key capabilities such as parallel strategies, sharding primitives, communication strategies, distributed startup, and fault tolerance, and describing how each feature is used on the NPU and the differences from native PyTorch.|&#8226; The Distributed section is displayed independently.<br>&#8226; Added the Overview section.<br>&#8226; Added the parallel strategy feature.<br>&#8226; Added the communication strategy feature.<br>&#8226; Refactored the communicator parameters. |
|[Operator Dispatch](../en/developer_notes/operator_dispatch/automatic_core_binding.md)|Through automatic core binding, Stream-level TaskQueue parallel dispatch, and compilation optimization, comprehensively improves the dispatch and program running performance of TorchNPU.|&#8226; The Operator Dispatch section is displayed independently.<br>&#8226; Added the taskqueue feature.|
|[NPUGraph](../en/developer_notes/npugraph.md)|NPUGraph is a static graph capture technology used in Eager mode (single operator execution mode). It defines and encapsulates a series of NPU kernels as a unit (that is, an operation graph), and starts multiple NPU operations through a single CPU operation, thereby reducing startup overhead.|The content is independent and optimized.|
|[Fault Diagnosis](../en/developer_notes/fault_diagnosis/feature_value_detection.md)|Without affecting the training performance and accuracy of large models, uses the silent data error feature value detection technology based on communication flows to achieve fast and stable identification of accuracy problems.|The content is independent and optimized.|
|[Custom Operator Adaptation Development](../en/developer_notes/custom_operator_adaptation/opplugin_operator_adaptation/adaptation_overview_opplugin.md)|Writes and calls custom operators based on OpPlugin plugins or C++ extensions.|The content is independent and optimized.|
|[TorchAir](https://gitcode.com/Ascend/torchair/blob/26.2.0/docs/en/overview.md)|As the graph mode capability extension library of Ascend TorchNPU, provides a torch.compile graph mode backend friendly to Ascend devices, implementing graph mode inference acceleration and optimization of PyTorch networks on the Ascend NPU.|&#8226; Added the feature of integrating custom operators into graphs without delivery components.<br>&#8226; Added the function of skipping the recapture check before each replay.<br>&#8226; Enhanced the SuperKernel fusion optimization function.|
|[Security Statement](../en/reference/security_statement.md)|Provides the software versions, system hardening requirements, security configurations (data storage, debugging APIs, running environments, and so on), permission configurations, and firewall settings of the TorchNPU, OpPlugin, TorchAir, and Ascend Extension for TensorPipe components.|Routine update.|

## Virus Scan Results

|Antivirus Software Name|Antivirus Software Version|Virus Database Version|Scan Time|Scan Result|
|---|---|---|---|---|
|QiAnXin|8.0.5.5260|2026-09-19 08:00:00.0|2026-09-20|No viruses or malicious code|
|Kaspersky|12.0.0.6672|2026-09-20 10:13:00.0|2026-09-20|No viruses or malicious code|
|Bitdefender|7.5.1.200224|7.101048|2026-09-20|No viruses or malicious code|

## Vulnerability Patching List

None

## Revision History

|Document|Release Date|Modification Description|
|--|--|--|
|01|2026-10-15|First official release|
