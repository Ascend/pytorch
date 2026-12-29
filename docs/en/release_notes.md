# Release Notes

## Key Features

- **Key API capabilities aligned with competing implementations**: Added APIs such as [`bernoulli_scalar`](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/en/api/native_api/pytorch_2-15-0/torch-Tensor.md#torch_Tensor_bernoulli_), [`torch.nn.TransformerEncoder/Decoder`](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/en/api/native_api/pytorch_2-15-0/torch-nn.md#transformer-layers), `torch._assert_async`, [`torch.nn.functional.rms_norm`](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/en/api/native_api/pytorch_2-15-0/torch-nn-functional.md#torchnnfunctionalrms_norm), and `torch._grouped_mm`, aligning with similar industry implementations (for PyTorch 2.10.0 and later).
- **[Decoupled Custom APIs (TACO)](https://gitcode.com/Ascend/taco/blob/master/README.en.md#usage)**: Decoupled from TorchNPU as an independent Whl package. After installing TorchNPU, users can run `import taco` to use the original `torch_npu.npu_*` custom operators with compatible calling methods (for PyTorch 2.10.0 and later).
- **[TaskQueue release thread started on demand](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/en/developer_notes/operator_dispatch/taskqueue/taskqueue_parallel_delivery.md)**: In pure opapi scenarios, avoids invalid CPU consumption caused by idle polling of the release thread by creating the release thread on demand for the first aclop task, improving performance in recommendation scenarios (for PyTorch 2.10.0 and later).
- **NpuExtension automatically enables BiSheng compilation of `.asc` code**: [`torch_npu.utils.cpp_extension.NpuExtension`](https://gitcode.com/Ascend/op-plugin/blob/26.3.0/examples/cpp_extension_asc/README_en.md#operator-adaptation-development) automatically uses BiSheng to compile `.asc` code concurrently, lowering the barrier for custom operator development (for PyTorch 2.10.0 and later).
- **[Memory Snapshot capability enhanced](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/en/developer_notes/memory_management/memory_snapshot.md#memory-snapshot)**: Supports lightweight snapshots, event filtering, timestamps, metadata, compile context, and pinned host memory collection, improving troubleshooting of memory issues (for PyTorch 2.13.0 and later).
- **Support for External Event**: Added the [`torch.npu.Event(external=True)`](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/en/api/native_api/pytorch_2-15-0/torch-cuda.md#streams-and-events) parameter to create external event record and wait nodes during graph capture, synchronizing tasks inside and outside the graph (for PyTorch 2.13.0 and later).
- **[Symmetric Memory capability enhanced](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/en/developer_notes/distributed/communication_strategy/npushmem_ops.md#npushmem-symmetric-memory)**: Added non-blocking data transfer (Put/Get) and device-side signal synchronization mechanisms, supporting overlap of communication and computation, reducing cross-card synchronization overhead, and improving distributed training efficiency (for PyTorch 2.13.0 and later).
- **[Hierarchical link establishment enabled by default](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/en/developer_notes/distributed/communication_strategy/scalable_rootinfo_link_setup.md#scalable-rootinfo-hierarchical-link-setup)**: In large-scale cluster scenarios (communication domains with more than 128 ranks), multi-root parallel negotiation alleviates the single-root link establishment bottleneck, shortens communication domain initialization time, and improves distributed training startup efficiency (for PyTorch 2.10.0 and later).
- **FP8_E8M0 data type communication support**: On <term>Ascend 950PR&950DT products</term>, added support for the `torch.float8_e8m0fnu` data type in [non-reduction collective communication](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/en/api/native_api/pytorch_2-10-0/torch-distributed.md#collective-functions) and [point-to-point communication](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/en/api/native_api/pytorch_2-10-0/torch-distributed.md#point-to-point-communication), enhancing low-precision distributed training (for PyTorch 2.10.0 and later).
- **[Graph mode supports FXRT runtime acceleration](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/en/user_guide/torch_compile/compilation_backend/fxrt.md#fxrt)**: FXRT provides a high-performance execution runtime for graphs, reducing host scheduling overhead; it can serve as the C++ runtime of the Inductor backend or directly drive FX Graph execution efficiently (for PyTorch 2.13.0 and later).
- **[Inductor supports CV fusion](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/torch_npu/_inductor/docs/feature/triton_cv/overview.md)**: Builds Ascend-friendly Triton templates for mm/addmm/bmm, supports backward epilogue fusion, generates multi-dimensional tiling by splitting M/N/Batch, and selects the optimal kernel through Autotune (for PyTorch 2.10.0 and 2.13.0).
- **[Inductor supports ComboKernel](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/torch_npu/_inductor/docs/feature/inductor_feature_support.md)**: Horizontally fuses multiple independent operators without data dependencies, launching them once to reduce Kernel Launch count and avoid wasted compute (for PyTorch 2.10.0 and 2.13.0).

## Version Mapping

### Product Version Information

<table><tbody><tr id="row135479428341"><th class="firstcol" valign="top" width="26.25%" id="mcps1.1.3.1.1"><p id="p125478428345">Product Name</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers="mcps1.1.3.1.1 "><p id="p3547142103415"><span id="ph4778145519911">TorchNPU</span></p>
</td>
</tr>
<tr id="row11547114203412"><th class="firstcol" valign="top" width="26.25%" id="mcps1.1.3.2.1"><p id="p17547142103418">Product Version</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers="mcps1.1.3.2.1 "><p id="p2547184216342"><span id="ph1414342615376">26.3.0</span></p>
</td>
</tr>
<tr id="row854711422349"><th class="firstcol" valign="top" width="26.25%" id="mcps1.1.3.3.1"><p id="p354754216341">Version Type</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers="mcps1.1.3.3.1 "><p id="p2547114214349">Official Version</p>
</td>
</tr>
<tr id="row754461214611"><th class="firstcol" valign="top" width="26.25%" id="mcps1.1.3.4.1"><p id="p155445122062">Release Date</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers="mcps1.1.3.4.1 "><p id="p135443128613">December 2026</p>
</td>
</tr>
<tr id="row954744243418"><th class="firstcol" valign="top" width="26.25%" id="mcps1.1.3.5.1"><p id="p15471742193419">Maintenance Period</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers="mcps1.1.3.5.1 "><p id="p1154734212344">Refer to <a href="https://gitcode.com/Ascend/pytorch/blob/master/SUPPORT.md">Branch Maintenance Policy</a></p>
</td>
</tr>
</tbody>
</table>

### Related Product Version Mapping

The version compatibility table for firmware and drivers depends on all Ascend hardware and CANN versions. For specific selection, refer to [CANN Version Notes](https://gitcode.com/cann/release-management/blob/master/9.3.0/release-notes.md).

To extend TorchNPU capabilities, refer to [Compatible Software Libraries](./user_guide/libraries.md) for version requirements of the self-developed plugins provided by Ascend.

TorchNPU code branch names follow the naming rule **{PyTorch version}-{TorchNPU version}**, where the former is the PyTorch version matched by TorchNPU. The detailed matching is shown in the following table:

|TorchNPU Code Branch Name|PyTorch Version|TorchNPU Version|TorchNPU Installation Package Version|CANN Version|Python Version|Triton-Ascend Version|
|--|--|--|--|--|--|--|
|v2.10.0-26.3.0|2.10.0|26.3.0|2.10.0.post9|9.3.0|Python3.10.*x*, Python3.11.*x*, Python3.12.*x*, Python3.13.*x*, Python3.14.*x*|v3.6.0|
|v2.11.0-26.3.0|2.11.0|26.3.0|2.11.0.post5|9.3.0|Python3.10.*x*, Python3.11.*x*, Python3.12.*x*, Python3.13.*x*, Python3.14.*x*|No compatible version|
|v2.12.0-26.3.0|2.12.0|26.3.0|2.12.0.post5|9.3.0|Python3.10.*x*, Python3.11.*x*, Python3.12.*x*, Python3.13.*x*, Python3.14.*x*|No compatible version|
|v2.13.0-26.3.0|2.13.0|26.3.0|2.13.0.post2|9.3.0|Python3.10.*x*, Python3.11.*x*, Python3.12.*x*, Python3.13.*x*, Python3.14.*x*|v3.6.0|
|v2.14.0-26.3.0|2.14.0|26.3.0|2.14.0.post2|9.3.0|Python3.10.*x*, Python3.11.*x*, Python3.12.*x*, Python3.13.*x*, Python3.14.*x*|No compatible version|
|v2.15.0-26.3.0|2.15.0|26.3.0|2.15.0.post1|9.3.0|Python3.11.*x*, Python3.12.*x*, Python3.13.*x*, Python3.14.*x*|No compatible version|

## Version Compatibility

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
    <th class="tg-amwm" colspan="5">CANN Version</th>
  </tr>
  <tr>
    <th class="tg-c3ow">8.5.0</th>
    <th class="tg-c3ow">9.0.X</th>
    <th class="tg-c3ow">9.1.X</th>
    <th class="tg-c3ow">9.2.X</th>
    <th class="tg-c3ow">9.3.X</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-c3ow">7.3.0</td>
    <td class="tg-c3ow">Y</td>
    <td class="tg-c3ow">Y</td>
    <td class="tg-c3ow">Y</td>
    <td class="tg-c3ow">Y</td>
    <td class="tg-baqh">Y</td>
  </tr>
  <tr>
    <td class="tg-baqh">26.0.X</td>
    <td class="tg-baqh">Y</td>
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
    <td class="tg-baqh">Y</td>
  </tr>
  <tr>
    <td class="tg-baqh">26.2.X</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
  </tr>
  <tr>
    <td class="tg-baqh">26.3.X</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
    <td class="tg-baqh">Y</td>
  </tr>
</tbody>
</table>

## Update Notes

### New Features

#### Graph Mode

- **Graph mode supports FXRT runtime acceleration**: FXRT provides a high-performance execution runtime for graphs, reducing host scheduling overhead; it can serve as the C++ runtime of the Inductor backend or directly drive FX Graph execution efficiently. A new GERT mode solidifies graph scheduling into a model-specific ProgramBody for targeted C++-level optimization (for PyTorch 2.13.0 and later, [PR #49625](https://gitcode.com/Ascend/pytorch/pull/49625)).
- **Inductor supports CV fusion**: Builds Ascend-friendly Triton templates for mm/addmm/bmm, supports backward epilogue fusion, generates multi-dimensional tiling by splitting M/N/Batch, and selects the optimal kernel through Autotune (for PyTorch 2.10.0 and 2.13.0, [PR #47729](https://gitcode.com/Ascend/pytorch/pull/47729)).
- **GraphTree execution capability and performance optimization**: Supports multi-threaded compilation (TLS closure cache, serialized `warmup`/`capture`, lock-free replay), `torch.cond` control flow (branch warmup and if-node recording), and identifies kernel-free partitions to skip creation, capture, and replay of empty Graphs; integrates the `cudagraph_capture_sizes` allowlist to limit the number of dynamic-shape Graphs. Eliminates cross-thread state interference and empty-graph overhead, significantly reducing memory and recording overhead in dynamic-shape scenarios (for PyTorch 2.13.0 and later, [PR #48166](https://gitcode.com/Ascend/pytorch/pull/48166), [PR #48238](https://gitcode.com/Ascend/pytorch/pull/48238)).
- **Improved correctness of graph compile inputs and memory semantics**: Adds storage-copy fallback for self-overlap inputs such as `as_strided`, special strides, and expanded views to fix silent wrong results; extends input entry from int-only to `torch.Generator`, `DeviceMesh`, `ProcessGroup`, custom classes, and more, enabling reduce-overhead for distributed, RNG, and custom-class models; implements user-visible output cloning, cloning live outputs (including alias/view) outside the pool before switching and reusing memory pools to avoid outputs being overwritten (for PyTorch 2.13.0 and later, [PR #48237](https://gitcode.com/Ascend/pytorch/pull/48237), [PR #48240](https://gitcode.com/Ascend/pytorch/pull/48240)).
- **GraphTree long-run stability and observability improvements**: Fixes long-run issues such as invalid rerecord limit, mismatch miscounting, false failures of async memory pool release, and weakref metadata inconsistency crashes; carries compile_id, mode, function, input summary, and rerecord reason through the entire warmup, record, replay, and checkpoint flow, completing timing points and error prompts. Improves reliability in repeated recompile scenarios so that complex issues can be traced by compile_id without changing normal execution semantics (for PyTorch 2.13.0 and later, [PR #48236](https://gitcode.com/Ascend/pytorch/pull/48236), [PR #48242](https://gitcode.com/Ascend/pytorch/pull/48242)).
- **NPUGraph ecosystem integration and upstream interface alignment**: Exposes the NPUGraph native aclmdlRI handle (`raw_npu_graph_exec()`), allowing customers to connect to external ACL interfaces and toolchains without ctypes or internal structures; adapts upstream `cudagraph_mark_warmup_incomplete` to support active rewarmup for unstable warmup such as autotune and execution plan changes, avoiding recording unstable behavior into the Graph. Reuses public upstream interfaces without adding private APIs; NPU and CUDA user code is fully consistent and automatically degrades on PyTorch 2.13.0 without affecting execution (for PyTorch 2.13.0 and later, [PR #49023](https://gitcode.com/Ascend/pytorch/pull/49023), [PR #49200](https://gitcode.com/Ascend/pytorch/pull/49200)).

#### Distributed

- **Communication supports FP8_E8M0 data type**: Non-reduction communication operators on <term>Ascend 950PR&950DT products</term> support the FP8_E8M0 data type, enabling low-precision communication with this type (for PyTorch 2.10.0 and later, [PR #49096](https://gitcode.com/Ascend/pytorch/pull/49096)).
- **Flight Recorder community alignment**: The Flight Recorder architecture follows the community mainline, supports recording communication execution status and duration, and exports diagnostic information on exceptions, improving distributed communication fault location (for PyTorch 2.13.0 and later, [PR #49320](https://gitcode.com/Ascend/pytorch/pull/49320)).
- **Watchdog community alignment**: The Watchdog architecture follows the community mainline, improving communication timeout detection, heartbeat monitoring, and asynchronous error handling, and enhancing distributed communication fault awareness and handling (for PyTorch 2.13.0 and later, [PR #49642](https://gitcode.com/Ascend/pytorch/pull/49642)).
- **Symmetric memory supports synchronization signals**: Symmetric memory adds `put_signal`, `wait_signal`, and `barrier` APIs to support cross-rank signal notification, waiting, and intra-group synchronization, enhancing synchronization control of symmetric memory (for PyTorch 2.13.0 and later, [PR #49882](https://gitcode.com/Ascend/pytorch/pull/49882)).
- **Symmetric memory supports non-blocking read/write**: Symmetric memory adds `npushmem_put_nbi` and `npushmem_get_nbi` APIs to support cross-rank non-blocking read/write of symmetric memory, improving communication-computation overlap in symmetric memory scenarios (for PyTorch 2.13.0 and later, [PR #48992](https://gitcode.com/Ascend/pytorch/pull/48992)).

#### APIs

- **Decoupled Custom APIs (TACO)**: TACO (Torch Ascend Custom Operators) is released as an independent Whl package decoupled from TorchNPU. After installing TorchNPU, users can run `import taco` to use the original `torch_npu.npu_*` custom operators without code changes, enabling independent iteration of official and custom operators (for PyTorch 2.10.0 and later, [PR #6088](https://gitcode.com/Ascend/op-plugin/pull/6088)).
- **autocast reuses community registration logic**: Aligns with the community autocast registration logic so that the NPU side no longer perceives changes to the upstream community autocast registration list, reducing maintenance costs (for PyTorch 2.7.1 and later, [PR #48173](https://gitcode.com/Ascend/pytorch/pull/48173)).
- **NpuExtension automatically uses BiSheng to compile `.asc` code**: `torch_npu.utils.cpp_extension.NpuExtension` automatically uses BiSheng to compile `.asc` code concurrently, lowering the barrier for custom operator development (for PyTorch 2.10.0 and later, [PR #6180](https://gitcode.com/Ascend/op-plugin/pull/6180)).
- **Added `bernoulli_scalar` random number sequence benchmarked against H20**: On <term>Ascend 950PR&950DT products</term>, `bernoulli_.scalar` random number capabilities align with the community implementation ([PR #6063](https://gitcode.com/Ascend/op-plugin/pull/6063)).
- **Added `torch.nn.functional.rms_norm` fused operator support**: Registers and implements `aten::_fused_rms_norm/aten::_fused_rms_norm_backward` on <term>Ascend 950PR&950DT products</term>, fusing the six basic operators of RMSNorm forward (pow→mean→add→rsqrt→mul→mul) and multiple small operator chains in backward into a single Kernel launch to improve performance ([PR #6132](https://gitcode.com/Ascend/op-plugin/pull/6132)).
- **Added `nn.TransformerEncoder/Decoder` series APIs**: Adds NPU access for three aten operators `_transformer_encoder_layer_fwd`, `_nested_tensor_from_mask_left_aligned`, and `_nested_tensor_from_mask`; `_native_multi_head_attention` preferentially calls the `npu_fusion_attention` fused operator when conditions are met, and falls back to small-operator composition otherwise, avoiding CPU fallback overhead (for PyTorch 2.13.0 and later, CANN 9.1.0 and later, [PR #6092](https://gitcode.com/Ascend/op-plugin/pull/6092), [PR #6256](https://gitcode.com/Ascend/op-plugin/pull/6256)).
- **Added `torch._assert_async` support**: `torch._assert_async` supports device-side assertions on NPU, calling aclnnAssertAsync on the device when conditions are met without returning data to the host for synchronous checks each time (for CANN 9.3.0 and later, and only for <term>Atlas training products</term> or <term>Ascend 950PR&950DT products</term>, [PR #6173](https://gitcode.com/Ascend/op-plugin/merge_requests/6173), [PR #6442](https://gitcode.com/Ascend/op-plugin/merge_requests/6442)).
- **Added `pdist`/`cdist` second-order gradient support**: Adds second-order derivative capability for `pdist`/`cdist`, implements `_pdist_backward` on NPU so `pdist` backward supports differentiation again, and hardens `cdist` backward. `pdist` is equivalent to the upper triangle of `cdist` when x1=x2; gradients are expanded into a symmetric matrix and reused by `cdist` backward (for PyTorch 2.14.0 and later, [PR #6086](https://gitcode.com/Ascend/op-plugin/merge_requests/6086)).
- **Added `torch.linalg.matrix_sqrth` and NPU adaptation**: Computes the principal square root of a symmetric matrix, including backward propagation and forward-mode differentiation (JVP), aligning with the PyTorch 2.14 community operator. Uses an SVD-equivalent implementation and supports only float32 (for PyTorch 2.14.0 and later, [PR #6146](https://gitcode.com/Ascend/op-plugin/merge_requests/6146)).

#### Basic Framework

- **libtorch_npu unified C++ core source**: Decouples Python bindings from the C++ core implementation at the source level so that `BUILD_LIBTORCH` and Whl package builds of `libtorch_npu.so` use the same C++ core source (for PyTorch 2.10.0 and later, [PR #48215](https://gitcode.com/Ascend/pytorch/pull/48215)).
- **NPU Event supports the `external` parameter**: `torch.npu.Event(external=True)` can record and wait for external events during graph capture; the record and wait modes of events must satisfy NPU binding constraints (for PyTorch 2.13.0 and later, [PR #48374](https://gitcode.com/Ascend/pytorch/pull/48374)).
- **NPU cache allocator supports configuring memory allocation policies**: Adds the `mem_malloc_policy` configuration to `PYTORCH_NPU_ALLOC_CONF`, supporting selection of page size policies and bandwidth policies for non-virtual memory allocation (for PyTorch 2.10.0 and later, [PR #49101](https://gitcode.com/Ascend/pytorch/pull/49101), [PR #49264](https://gitcode.com/Ascend/pytorch/pull/49264), etc.).
- **Mempool registration supports recording allocation order**: Completes the `registration_counter` field of memory segments to provide memory pool registration information sorted by allocation order (for PyTorch 2.10.0 and later, [PR #49124](https://gitcode.com/Ascend/pytorch/pull/49124), [PR #49123](https://gitcode.com/Ascend/pytorch/pull/49123), etc.).
- **Memory snapshot supports lightweight queries**: `memory_snapshot()` and `MemPool.snapshot()` add the `include_traces` parameter to query only memory segments and memory block status, skipping historical events and external annotations (for PyTorch 2.13.0 and later, [PR #49662](https://gitcode.com/Ascend/pytorch/pull/49662)).
- **Memory history supports on-demand collection**: `_record_memory_history()` supports clearing history, filtering events, collecting global annotations and compile context, and separately controlling recording of pinned host memory and NPU memory (for PyTorch 2.13.0 and later, [PR #48045](https://gitcode.com/Ascend/pytorch/pull/48045), [PR #48148](https://gitcode.com/Ascend/pytorch/pull/48148), etc.).
- **Memory snapshot adds event timestamps and metadata**: Snapshot traces support microsecond timestamps `time_us`, caller metadata `user_metadata`, and allocator internal metadata `internal_metadata` (for PyTorch 2.13.0 and later, [PR #48034](https://gitcode.com/Ascend/pytorch/pull/48034), [PR #49528](https://gitcode.com/Ascend/pytorch/pull/49528), etc.).
- **Memory defragmentation OOM prompt**: When `expandable_segments` is enabled, temporary OOMs that were previously handled silently during memory defragmentation now print memory information `expandable_segments:memory mapping failed with OOM ...`. This prompt is part of the normal cache reclamation and retry mechanism of the memory allocator; after a successful retry, services run normally without additional processing (for PyTorch 2.13.0 and later, [PR #48361](https://gitcode.com/Ascend/pytorch/pull/48361)).
- **NPU cross-stream access check covers backward propagation and communication**: The NPU checking tool (NPU sanitizer) can observe tensor access in the autograd engine, collective communication, and point-to-point communication, helping locate synchronization problems in multi-stream training (for PyTorch 2.10.0 and later, [PR #50324](https://gitcode.com/Ascend/pytorch/pull/50324), [PR #50325](https://gitcode.com/Ascend/pytorch/pull/50325), etc.).

#### Open Source Engineering

- **CI pipeline switched to GitCode Action**: Further improves community collaboration efficiency and reduces project onboarding and maintenance costs, providing developers with a more transparent, traceable, and collaborative CI/CD experience ([PR #46233](https://gitcode.com/Ascend/pytorch/pull/46233)).
- **CI test case selection switched to coverage-based precise selection**: Selects test cases based on PR changes and test coverage correlation, reducing invalid execution and focusing on change risks, improving test care efficiency and change regression quality by about 60% ([PR #49787](https://gitcode.com/Ascend/pytorch/pull/49787)).

### Performance Optimization

#### Graph Mode

- **Inductor supports ComboKernel**: Horizontally fuses multiple independent operators without data dependencies, launching them once to reduce Kernel Launch count and avoid wasted compute (for PyTorch 2.10.0 and 2.13.0, [PR #49271](https://gitcode.com/Ascend/pytorch/pull/49271)).
- **Inductor DVM backend supports layered compile cache**: Supports persistence and cross-process reuse of Dynamo precompiled packages, AOTAutograd, and FXGraph compile artifacts; completes FX fallback subgraph and constant restoration, delayed backward compile configuration context management, and runtime environment compatibility verification, reducing repeated compilation overhead. Compared with cold compilation, caching_precompile reduces compile time by 96%; compared with fx_graph_cache, caching_precompile reduces compile time by 84% (for PyTorch 2.10.0 and later, [PR #49420](https://gitcode.com/Ascend/pytorch/pull/49420)).
- **Graph mode supports FakeTensor Dispatch Cache**: Graph mode (including the DVM path) enables FakeTensor Dispatch Cache, reusing fake-op dispatch results that meet cache conditions by key, avoiding repeated meta kernel execution and reducing `torch.compile` tracing overhead, accelerating DVM compilation of a 2-layer Transformer by about 11% (for PyTorch 2.10.0 and later, [PR #48706](https://gitcode.com/Ascend/pytorch/pull/48706)).

#### Distributed

**gather communication memory optimization**: Optimizes memory allocation by replacing many independent memory allocations for small tensors with a unified allocation, reducing overhead caused by memory alignment (for PyTorch 2.10.0 and later, [PR #49830](https://gitcode.com/Ascend/pytorch/pull/49830)).

#### APIs

- **rms_norm fused operator performance improved**: Forward fuses 6 basic operators into 1 Kernel; under typical LLM shapes (bf16/fp32), end-to-end forward performance improves by 1.76x and overall forward and backward performance by 3.00x (for PyTorch 2.9.0 and later, newly adapted to <term>Ascend 950PR&950DT products</term>, [PR #6132](https://gitcode.com/Ascend/op-plugin/pull/6132)).
- **`nn.TransformerEncoder/Decoder` fast path support**: Preferentially calls the fused operator implementation while supporting fallback to small-operator composition, avoiding extra CPU fallback overhead (for PyTorch 2.13.0 and later, [PR #6092](https://gitcode.com/Ascend/op-plugin/pull/6092), [PR #6256](https://gitcode.com/Ascend/op-plugin/pull/6256)).
- **Native `torch._grouped_mm` operator NPU adaptation**: No longer falls back to CPU execution with per-group mm loops; uses a fused Kernel for grouped matrix multiplication, supporting M-axis grouping, K-axis grouping, and multiple input combinations for common MoE scenarios; compared with per-group mm, forward performance improves by 1.5x and backward by 1.1x (for PyTorch 2.10.0 and later, [PR #6088](https://gitcode.com/Ascend/op-plugin/pull/6088)).
- **TaskQueue release thread started on demand**: After TaskQueue is enabled, Repository initialization no longer unconditionally creates an asynchronous release thread, avoiding invalid CPU consumption from idle polling in pure opapi scenarios; the first aclop task creates the release thread on demand and restores the original asynchronous release path (for PyTorch 2.7.1 and later, [PR #46370](https://gitcode.com/Ascend/pytorch/pull/46370)).
- **Fixed integer scalar boundary overflow for clamp/hardtanh**: Fixes silent overflow and mismatch with CPU results when integer tensors on NPU call `clamp`/`hardtanh` with out-of-range scalar boundaries. The fix aligns with upstream semantics by PyTorch version: starting from PyTorch 2.15.0, harmless out-of-range values are saturated and harmful out-of-range values raise an error; earlier versions match the CPU/CUDA behavior of the corresponding version (for PyTorch 2.7.1 and later, [PR #6397](https://gitcode.com/Ascend/op-plugin/pull/6397), [PR #6443](https://gitcode.com/Ascend/op-plugin/pull/6443)).

#### Basic Framework

- **Reduce lock contention while NPU Event waits**: Pauses high-frequency checks before event submission, reducing lock contention between waiting threads and event recording threads in batched send/receive tasks (`batch_isend_irecv`) (for PyTorch 2.10.0 and later, [PR #51108](https://gitcode.com/Ascend/pytorch/pull/51108), etc.).
- **Reduce host memory retention during frequent memory statistics queries**: Eliminates closure reference cycles inside `memory_stats()` and `host_memory_stats()`, reducing retention of statistics results when garbage collection (GC) is disabled or delayed (for PyTorch 2.13.0 and later, [PR #48729](https://gitcode.com/Ascend/pytorch/pull/48729)).

### Key Feature Changes

#### Graph Mode

None

#### Distributed

**Hierarchical link establishment in communication domains enabled by default**: Hierarchical link establishment changes from disabled by default to enabled by default. In large-scale clusters, the communication domain link establishment mode may change; cluster scripts that depend on the original link establishment timing should note behavioral differences during initialization (for PyTorch 2.10.0 and later, [PR #48869](https://gitcode.com/Ascend/pytorch/pull/48869)).

#### APIs

None

#### Basic Framework

None

#### Open Source Engineering

None

### API Changes

This chapter describes API changes including addition, modification, deprecation, and deletion. API changes reflect only code-level changes and do not include documentation improvements in language, format, links, and so on.

- Added: APIs added in this version.
- Modified: APIs modified compared with the previous version.
- Deprecated: APIs that stop evolving from the version where deprecation is declared and may be removed one year after declaration.
- Deleted: APIs removed in this version.

For specific API changes (function prototypes, parameter descriptions, call examples, etc.), refer to the "[Custom APIs](https://gitcode.com/Ascend/op-plugin/blob/26.3.0/docs/en/custom_APIs/menu_Pytorch_API.md)" and "[Native APIs](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/en/api/native_api/_menu_pt_native_apis.md)" documents. This table does not repeat them.

Summary of TorchNPU native API changes:

| Version Changed | Class Name/API Prototype | Change Type | CANN Dependency Version Notes |
|---|---|---|---|
| PyTorch 2.10.0 | aten::_fused_rms_norm | Added | Requires CANN 9.1.0 or later |
| PyTorch 2.10.0 | aten::_fused_rms_norm_backward | Added | Requires CANN 9.1.0 or later |
| PyTorch 2.10.0 | aten::_transformer_encoder_layer_fwd | Added | Requires CANN 9.1.0 or later |
| PyTorch 2.10.0 | aten::_nested_tensor_from_mask_left_aligned | Added | Does not depend on a specific CANN version |
| PyTorch 2.10.0 | aten::_nested_tensor_from_mask | Added | Does not depend on a specific CANN version |
| PyTorch 2.10.0 | torch._assert_async | Added | Requires CANN 9.3.0 or later |
| PyTorch 2.14.0, 2.15.0 | torch._pdist_backward | Added | Does not depend on a specific CANN version |
| PyTorch 2.14.0, 2.15.0 | torch.linalg.matrix_sqrth | Added | Does not depend on a specific CANN version |
| PyTorch 2.10.0 | torch.nn.GRU (dynamic sequence length) | Modified | Does not depend on a specific CANN version |
| PyTorch 2.10.0 | torch.nn.functional.rms_norm | Modified | Requires CANN 9.1.0 or later |
| PyTorch 2.10.0 | torch.autocast | Modified | Does not depend on a specific CANN version |
| PyTorch 2.10.0 | torch._grouped_mm | Modified | Does not depend on a specific CANN version |

> [!NOTE]
>
> Except for APIs with specific versions listed separately in the table, API changes for PyTorch 2.11.0, 2.12.0, 2.13.0, 2.14.0, and 2.15.0 are the same as those for PyTorch 2.10.0.

Summary of TorchNPU custom API changes:

| Version Changed | Class Name/API Prototype | Change Type | CANN Dependency Version Notes |
|---|---|---|---|
| PyTorch 2.10.0 |(beta)torch_npu.distributed.functional_all_reduce | Added | Requires CANN 9.3.0 |
| PyTorch 2.10.0 | torch_npu.npu_grouped_matmul | Modified | Does not depend on a specific CANN version |
| PyTorch 2.10.0 | torch_npu.profiler._ExperimentalConfig | Modified | Requires CANN 9.3.0 |

> [!NOTE]
>
> Except for APIs with specific versions listed separately in the table, API changes for PyTorch 2.11.0, 2.12.0, 2.13.0, 2.14.0, and 2.15.0 are the same as those for PyTorch 2.10.0.

### Resolved Issues

#### Graph Mode

- Fixed the issue that Triton kernel compilation failed in graph mode under autocast: passes `triton_kernel_wrapper_mutation` through AutocastPrivateUse1 ([PR #50429](https://gitcode.com/Ascend/pytorch/pull/50429)).
- Fixed the issue that in dynamic-shape scenarios, boolean indexing followed by `contiguous()` could incorrectly create data-dependent guards on symbolic sizes and cause compilation failure ([PR #50192](https://gitcode.com/Ascend/pytorch/pull/50192)).

#### Distributed

Fixed the issue of long dispatch time in some `batch_isend_irecv` scenarios: when `batch_isend_irecv` and `sync` are called at the same time, lock contention causes an abnormal increase in dispatch time ([PR #51107](https://gitcode.com/Ascend/pytorch/merge_requests/51107)).

#### APIs

- Fixed the error caused by missing NPU implementation of the `_transformer_encoder_layer_fwd` operator used by `nn.TransformerEncoder` forward ([PR #6092](https://gitcode.com/Ascend/op-plugin/pull/6092), [PR #6256](https://gitcode.com/Ascend/op-plugin/pull/6256)).
- Fixed the issue that in PyTorch 2.10.0, the gmm API still used small-operator composition and was inconsistent with the fused operator path ([PR #6088](https://gitcode.com/Ascend/op-plugin/pull/6088)).

#### Basic Framework

- Fixed the issue where OOM was still reported after memory allocation retry succeeded (for PyTorch 2.10.0 and later, [PR #48965](https://gitcode.com/Ascend/pytorch/pull/48965), [PR #48966](https://gitcode.com/Ascend/pytorch/pull/48966), [PR #48967](https://gitcode.com/Ascend/pytorch/pull/48967), [PR #48361](https://gitcode.com/Ascend/pytorch/pull/48361), [Issue #5258](https://gitcode.com/Ascend/pytorch/issues/5258), [Issue #5578](https://gitcode.com/Ascend/pytorch/issues/5578)).
- Fixed the issue where deep copy of views of different data types sharing the same underlying storage failed (for PyTorch 2.10.0 and later, [PR #48429](https://gitcode.com/Ascend/pytorch/pull/48429), [PR #48430](https://gitcode.com/Ascend/pytorch/pull/48430), [PR #48442](https://gitcode.com/Ascend/pytorch/pull/48442), [PR #48033](https://gitcode.com/Ascend/pytorch/pull/48033), [Issue #5378](https://gitcode.com/Ascend/pytorch/issues/5378)).
- Fixed the issue of accessing invalid addresses during multi-stream graph replay because side-stream allocations were not included in the graph memory pool (for PyTorch 2.13.0 and later, [PR #49380](https://gitcode.com/Ascend/pytorch/pull/49380), [Issue #5933](https://gitcode.com/Ascend/pytorch/issues/5933)).

#### Open Source Engineering

None

### Known Issues

**Issue 1**: Host memory keeps growing after OOM snapshot is enabled

  - **Phenomenon**: After `OOM_SNAPSHOT_ENABLE=1` is set, the allocator starts unbounded event recording on the first NPU operation, which may cause host memory to keep growing.

  - **Fix status**: This issue has been reported on PyTorch 2.13.0; the fixing PR has not been verified yet ([Issue #6625](https://gitcode.com/Ascend/pytorch/issues/6625)).

**Issue 2**: Host-bound network performance regression from PyTorch 2.10.0 to PyTorch 2.15.0 (upstream community issue)

  - **Phenomenon**: A major refactoring occurred between native PyTorch 2.9.0 and PyTorch 2.10.0 ([PR #163394](https://github.com/pytorch/pytorch/pull/163394), [PR #167564](https://github.com/pytorch/pytorch/pull/167564), commit `2b5eabc74b1`). Starting from PyTorch 2.10.0, the C++ side holds the Python GIL, causing blocking.

  - **Impact**: Performance of some host-bound networks (such as YOLO and autonomous driving networks, including related networks adapted to DrivingSDK) drops by more than 10%.

  - **Current status**: Upstream has fixed this issue via [PR #207358](https://github.com/pytorch/pytorch/pull/207358). PyTorch 2.10.0 to 2.15.0 are still affected; whether PyTorch 2.16.0 includes the fix is not yet determined, and PyTorch 2.17.0 is planned to include it.

  - **Planned solution**: TorchNPU plans to release a patch in Q1 2027 to work around this issue on PyTorch 2.10.0 to 2.15.0.

**Issue 3**: Mixed C++/Python dependencies in `libtorch_npu.so` in the Whl package

  - **Phenomenon**: The `libtorch_npu.so` in the current Whl package contains Python dependencies; the pure C++ `libtorch_npu.so` built with `BUILD_LIBTORCH` has the same name but different symbols.

  - **Impact**: The two ways of building `libtorch_npu.so` within the same process are incompatible; when loading a shared library with the same name repeatedly, only the first loaded library is reused.

  - **Planned solution**: To prepare for dynamic library splitting, TorchNPU 26.3.0 adds some external `libtorch_npu` APIs. To align with the PyTorch community interface opening policy, these APIs may be withdrawn in later versions; developers are advised to use the officially public libtorch APIs. The original linking behavior is temporarily retained; after the split is complete, `libtorch_npu.so` will no longer link directly to `libtorch_python.so`, and developers are advised to explicitly link this library in build scripts in advance. For details, refer to [libtorch_npu Python/C++ decoupling](https://gitcode.com/Ascend/pytorch/issues/5663).

**Issue 4**: Host memory may keep growing during distributed training with DTensor (PyTorch community upstream issue)

  - **Phenomenon**: When using PyTorch 2.10.0, 2.11.0, or 2.12.0 for DTensor distributed training, the host memory usage of the training process may keep growing with training steps.

  - **Root cause**: This issue originates from the native PyTorch DTensor implementation and can be triggered without loading TorchNPU. When constructing or recalculating an `OpSchema` comparison key, if `bool(schema_info)` is `False` (for example, `schema_info` is `None`), or if `schema_info.static_kwargkey` is `None`, PyTorch enters the [tuple branch](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/autograd/python_variable.cpp#L1732-L1799). This branch passes `args_to_hash_tup.release().ptr()` to `PyTuple_Pack()`. `release()` itself does not increase the reference count, but it prevents the C++ local object from releasing the original reference during destruction. `PyTuple_Pack()` adds a new reference to the comparison key without taking over the original reference. Therefore, after the comparison key is destroyed, the parameter tuple still has one extra reference, and objects such as `DTensorSpec` referenced by the tuple may not be released.

  - **Impact**: Affected scenarios may include FSDP2, native tensor parallelism (TP), and expert parallelism (EP) using DTensor to represent expert weights. Whether it is triggered depends on whether the operator enters the tuple branch. Different optimizers and parameter update methods may affect the trigger frequency and the amount of memory leaked each time.

  - **Planned solution**: TorchNPU does not separately port fixes or provide workaround patches for the affected versions above. PyTorch 2.13.0 already includes the upstream fix [PR #181792](https://github.com/pytorch/pytorch/pull/181792). After the fix, `args_to_hash_tup.ptr()` is called directly to obtain the pointer, and the local object destructor automatically releases the original reference. You are advised to upgrade to PyTorch 2.13.0 or later and install the matching TorchNPU according to the [Version Compatibility Table](https://gitcode.com/Ascend/pytorch/blob/master/COMPATIBILITY.md).

## Upgrade Impact

### Impact on the Existing System During Upgrade

- Impact on services

    A software version upgrade interrupts services.

- Impact on network communication

    No impact on communication.

### Impact on the Existing System After Upgrade

None

## Related Documents

|Document Name|Description|Update Notes|
|---|---|---|
|[Installation Guide](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download)|Provides instructions for installing the PyTorch framework training environment on Ascend devices, as well as upgrade and uninstallation operations.|&#8226; Added support for PyTorch 2.15.0.<br>&#8226; Removed installation guides for PyTorch 2.7.1 and 2.9.0.<br>&#8226; Added the "Compiling the TorchNPU Installation Package Shared Library" chapter.|
|[TorchNPU Overview](./user_guide/product_overview.md)|The TorchNPU plugin is a deep learning adaptation framework based on Ascend, enabling Ascend NPU to support the PyTorch framework and providing PyTorch users with strong computing power from Ascend AI processors.|No updates.|
|[Quick Start](./user_guide/quick_start.md)|Provides a simple model migration example using the simplest automatic migration method, helping users quickly migrate GPU model scripts to Ascend NPU.|No updates.|
|[Torch.compile](./user_guide/torch_compile/overview.md)|Significantly accelerates model training and inference through "dynamic graph capture + static graph optimization + efficient code generation".|&#8226; Added the dynamic shape chapter.<br>&#8226; Added the "FXRT" subsection to the "Compilation Backend" chapter.|
|[Torch.export](./user_guide/torch_export/overview.md)|An AOT (Ahead-of-Time) model export interface provided by PyTorch; receives an nn.Module and example inputs and converts the model into a serializable static computation graph (ExportedProgram).|Added the Torch.export document.|
|[Compatible Software Libraries](./user_guide/libraries.md)|Compatible software libraries that provide extension capabilities for TorchNPU.|Added three self-developed plugins: TACO, TorchAO Ascend, and TorchTitan Ascend.|
|[Troubleshooting](./user_guide/troubleshooting/troubleshooting_process.md)|Uses various abnormal fault phenomena that developers may encounter during inference and training as entry points, providing self-service fault locating and handling methods to help developers quickly locate and resolve faults.|&#8226; Updated the error code reference document for the "HCCL Timeout" case in the "Fault Case Collection" chapter.<br>&#8226; Added an explanation of the troubleshooting flowchart in the "Troubleshooting Process" chapter.|
|[Native APIs](./api/native_api/pytorch_2-15-0/overview.md)|Provides support status of native APIs for PyTorch 2.15.0/2.14.0/2.13.0/2.12.0/2.11.0/2.10.0 on Ascend devices.|&#8226; Removed the native API support lists for PyTorch 2.7.1 and PyTorch 2.9.0.<br>&#8226; Added the native API support list for PyTorch 2.15.0.|
|[Custom APIs](https://gitcode.com/Ascend/op-plugin/blob/26.3.0/docs/en/custom_APIs/overview.md)|Provides function prototypes, function descriptions, parameter descriptions, and call examples of TorchNPU custom APIs.|&#8226; Added support for PyTorch 2.15.0.<br>&#8226; For specific API changes, refer to [API Changes](#api-changes).|
|[Environment Variables](./api/environment_variable/env_variable_list.md)|Environment variables that can be used during TorchNPU training and online inference.|&#8226; Added "TORCH_DEVICE_BACKEND_AUTOLOAD" and "(beta)ACL_STREAM_TIMEOUT" to the "Device Initialization and Management" chapter.<br>&#8226; Added 18 timeout monitoring and fault recording (including Flight Recorder) environment variables such as "TORCH_HCCL_ENABLE_MONITORING", "TORCH_HCCL_DUMP_ON_TIMEOUT", and "TORCH_FR_BUFFER_SIZE" to the "Distributed Communication and Diagnosis" chapter.<br>&#8226; Added "TORCH_NPU_FXRT_EXECUTOR" to the "Graph Compilation (torch.compile / Inductor)" chapter.|
|[Memory Management](./developer_notes/memory_management/memory_resource_overview.md)|TorchNPU has built a complete memory management system that deeply integrates native PyTorch memory management mechanisms and provides multiple unique optimization capabilities for Ascend NPU hardware.|&#8226; Restructured the "Overview" chapter into a three-layer architecture of "PyTorch Native Layer", "NPU Device Memory Allocation Layer", and "NPU Feature Optimization Layer", and added the TorchNPU memory management feature table and the native PyTorch memory feature reuse table.<br>&#8226; Added event timestamp description to the "Memory Snapshot" chapter, and a complete CANN runtime allocator example to the "Custom Memory Allocator" chapter.|
|[Distributed](./developer_notes/distributed/distributed_overview.md)|Describes core supported features, covering parallelism strategies, sharding primitives, communication strategies, distributed startup, and fault tolerance, and explains how to use each feature on NPU and the similarities and differences from native PyTorch.|&#8226; Added "TP Parallelism Strategy" and "PP Parallelism Strategy" subsections to the "Parallelism Strategy" chapter.<br>&#8226; Added "HCCL Symmetric Memory Pool" and "NPUSHMEM Symmetric Memory" subsections to the "Communication Strategy" chapter.|
|[Operator Dispatch](./developer_notes/operator_dispatch/automatic_core_binding.md)|Improves TorchNPU dispatch and program execution performance through automatic core binding, Stream-level TaskQueue parallel dispatch, and compilation optimization.|&#8226; Added NPU service core binding range description and custom thread CPU affinity management guidance to the "Automatic Core Binding" chapter.<br>&#8226; Added performance impact and core binding restriction description of Stream-level parallel dispatch to the "TaskQueue Parallel Dispatch" chapter.|
|[NPUGraph](./developer_notes/npugraph.md)|NPUGraph is a static graph capture technology used in Eager Mode (single-operator execution mode). It defines and encapsulates a series of NPU kernels as a unit (an operation graph) and starts multiple NPU operations through a single CPU operation, reducing launch overhead.|Added tiling offload description and examples for <term>Ascend 950PR&950DT products</term>.|
|[Fault Diagnosis](./developer_notes/fault_diagnosis/feature_value_detection.md)|Without affecting large-model training performance and accuracy, uses communication-flow-based silent data error feature value detection technology to quickly and stably identify accuracy issues.|&#8226; Added the "Flight Recorder" chapter, including recording configuration, dump triggering, offline analysis, and raw data field description.<br>&#8226; Restructured the "WatchDog" chapter, clarifying the responsibilities of WatchDog, heartbeat monitoring thread, and flight recorder; expanded asynchronous error handling strategies from 2 to 4, and added timeout classification and common log troubleshooting instructions.|
|[Custom Operator Adaptation Development](./developer_notes/custom_operator_adaptation/opplugin_operator_adaptation/adaptation_overview_opplugin.md)|Describes how to write and call custom operators based on the OpPlugin plugin or C++ extensions.|No updates.|
|[TorchAir](https://gitcode.com/Ascend/torchair/blob/26.3.0/docs/en/overview.md)|As an Ascend TorchNPU graph mode capability extension library, it provides an Ascend-device-friendly torch.compile graph mode backend, implementing graph mode inference acceleration and optimization for PyTorch networks on Ascend NPU.|&#8226; Supports capturing torch.cond (for PyTorch 2.12.0 and later; cond branches do not participate in SuperKernel fusion).<br>&#8226; Supports dynamic parameter updates for cond branch operators without recapture, with a new skip-recapture-validation option.<br>&#8226; Supports torch.while_loop graph capture.<br>&#8226; Explicitly does not support collective communication and RNG operators.<br>&#8226; Adds static compilation core count configuration options (compiler_config, static_kernel_compile).<br>&#8226; Static compilation supports explicitly specifying a Gloo communication group (static_kernel_compile).|
|[Security Statement](./reference/security_statement.md)|Provides software versions, system hardening requirements, security configurations (data storage, debugging interfaces, runtime environment, etc.), permission configurations, firewall settings, and other settings for TorchNPU, OpPlugin, TorchAir, and Ascend Extension for TensorPipe components.|Routine update.|

## Virus Scan Results

|Antivirus Software Name|Antivirus Software Version|Virus Database Version|Scan Time|Scan Result|
|---|---|---|---|---|
|QiAnXin|8.0.5.5260|2026-11-27 08:00:00.0|2026-11-28|No viruses or malicious code|
|Kaspersky|12.0.0.6672|2026-11-27 10:12:00.0|2026-11-28|No viruses or malicious code|
|Bitdefender|7.5.1.200224|7.100857|2026-11-28|No viruses or malicious code|

## Vulnerability Patch List

None

|Document Version|Release Date|Revision Description|
|--|--|--|
|01|2026-12-15|First official release of TorchNPU 26.3.0.|
