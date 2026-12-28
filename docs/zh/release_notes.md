# 版本说明

## 关键特性

- **关键API能力对齐竞品实现**：新增[`bernoulli_scalar`](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/zh/api/native_api/pytorch_2-15-0/torch-Tensor.md#torch_Tensor_bernoulli_)、[`torch.nn.TransformerEncoder/Decoder`](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/zh/api/native_api/pytorch_2-15-0/torch-nn.md#transformer-layers)、`torch._assert_async`、[`torch.nn.functional.rms_norm`](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/zh/api/native_api/pytorch_2-15-0/torch-nn-functional.md#torchnnfunctionalrms_norm)、`torch._grouped_mm`等API，对齐业界同类实现（适配PyTorch 2.10.0及以上版本）。
- **[自定义API解耦独立（TACO）](https://gitcode.com/Ascend/taco/blob/master/README.md#使用)**：从TorchNPU解耦为独立Whl包，用户安装TorchNPU后`import taco`即可使用原`torch_npu.npu_*`自定义算子，调用方式兼容原有实现（适配PyTorch 2.10.0及以上版本）。
- **[TaskQueue释放线程按需启动](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/zh/developer_notes/operator_dispatch/taskqueue/taskqueue_parallel_delivery.md)**：纯opapi场景避免释放线程空转轮询带来的无效CPU消耗，改为首个aclop任务按需创建释放线程，支撑推荐场景性能优化（适配PyTorch 2.10.0及以上版本）。
- **NpuExtension支持自动启用毕昇编译`.asc`代码**：[`torch_npu.utils.cpp_extension.NpuExtension`](https://gitcode.com/Ascend/op-plugin/blob/26.3.0/examples/cpp_extension_asc/README.md#算子适配开发)支持自动使用毕昇并发编译`.asc`代码，降低自定义算子开发门槛（适配PyTorch 2.10.0及以上版本）。
- **[内存快照（Memory Snapshot）能力增强](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/zh/developer_notes/memory_management/memory_snapshot.md#内存快照)**：支持轻量级快照、事件过滤、时间戳、元数据、编译上下文及锁页主机内存采集，提升内存问题定位能力（适配PyTorch 2.13.0及以上版本）。
- **支持外部事件（External Event）**：新增[`torch.npu.Event(external=True)`](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/zh/api/native_api/pytorch_2-15-0/torch-cuda.md#streams-and-events)参数，支持在图捕获期间创建外部事件记录与等待节点，实现图内与图外任务的同步（适配PyTorch 2.13.0及以上版本）。
- **[对称内存（Symmetric Memory）能力增强](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/zh/developer_notes/distributed/communication_strategy/npushmem_ops.md#npushmem对称内存)**：新增非阻塞数据传输（Put/Get）及设备侧信号同步机制，支持通信与计算重叠，降低跨卡同步开销，提升分布式训练效率（适配PyTorch 2.13.0及以上版本）。
- **[分级建链默认开启](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/zh/developer_notes/distributed/communication_strategy/scalable_rootinfo_link_setup.md#scalable-rootinfo分级建链)**：在大规模集群场景下（通信域超过128个Rank），通过多Root并行协商缓解单Root建链性能瓶颈，缩短通信域初始化时间，提升分布式训练启动效率（适配PyTorch 2.10.0及以上版本）。
- **支持FP8_E8M0数据类型通信**：在<term>Ascend 950PR&950DT系列产品</term>上新增对`torch.float8_e8m0fnu`数据类型的[非归约类集合通信](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/zh/api/native_api/pytorch_2-10-0/torch-distributed.md#collective-functions)及[点对点通信](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/zh/api/native_api/pytorch_2-10-0/torch-distributed.md#point-to-point-communication)支持，增强分布式低精度训练能力（适配PyTorch 2.10.0及以上版本）。
- **[图模式支持FXRT运行时加速](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/zh/user_guide/torch_compile/compilation_backend/fxrt.md#fxrt)**：FXRT为图提供高性能的执行运行时，降低host调度开销；可作为Inductor后端的C++运行时，也可直接驱动FX Graph高效执行（适配PyTorch 2.13.0及以上版本）。
- **[Inductor支持CV融合](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/torch_npu/_inductor/docs/feature/triton_cv/overview.md#triton-cv特性介绍)**：构建昇腾亲和的mm/addmm/bmm相关的Triton模板，支持epilogue向后融合；通过切M/N/Batch生成多维tiling；基于Autotune选择最优Kernel（适配PyTorch 2.10.0及PyTorch 2.13.0版本）。
- **[Inductor支持ComboKernel](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/torch_npu/_inductor/docs/feature/inductor_feature_support.md#已支持的特性)**：对相互独立、无数据依赖的多个算子做水平融合，一次下发，减少Kernel Launch次数，减少算力浪费（适配PyTorch 2.10.0及PyTorch 2.13.0版本）。

## 版本配套说明

### 产品版本信息

<table><tbody><tr id="row135479428341"><th class="firstcol" valign="top" width="26.25%" id="mcps1.1.3.1.1"><p id="p125478428345">产品名称</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers="mcps1.1.3.1.1 "><p id="p3547142103415"><span id="ph4778145519911">TorchNPU</span></p>
</td>
</tr>
<tr id="row11547114203412"><th class="firstcol" valign="top" width="26.25%" id="mcps1.1.3.2.1"><p id="p17547142103418">产品版本</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers="mcps1.1.3.2.1 "><p id="p2547184216342"><span id="ph1414342615376">26.3.0</span></p>
</td>
</tr>
<tr id="row854711422349"><th class="firstcol" valign="top" width="26.25%" id="mcps1.1.3.3.1"><p id="p354754216341">版本类型</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers="mcps1.1.3.3.1 "><p id="p2547114214349">正式版本</p>
</td>
</tr>
<tr id="row754461214611"><th class="firstcol" valign="top" width="26.25%" id="mcps1.1.3.4.1"><p id="p155445122062">发布时间</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers="mcps1.1.3.4.1 "><p id="p135443128613">2026年12月</p>
</td>
</tr>
<tr id="row954744243418"><th class="firstcol" valign="top" width="26.25%" id="mcps1.1.3.5.1"><p id="p15471742193419">维护周期</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers="mcps1.1.3.5.1 "><p id="p1154734212344">参考<a href="https://gitcode.com/Ascend/pytorch/blob/master/SUPPORT.md">分支维护策略</a></p>
</td>
</tr>
</tbody>
</table>

### 相关产品版本配套说明

固件和驱动的版本配套表与所有的昇腾硬件及CANN版本相关，具体选择请参考[CANN版本说明](https://gitcode.com/cann/release-management/blob/master/9.3.0/release-notes.md)。

为扩展TorchNPU能力，昇腾提供的自研插件，其版本要求说明请参考[配套软件库](./user_guide/libraries.md)。

TorchNPU代码分支名称采用 **\{PyTorch版本\}-\{TorchNPU版本\}** 的命名规则，前者为TorchNPU匹配的PyTorch版本，详细匹配如下表：

|TorchNPU代码分支名称|PyTorch版本|TorchNPU版本|TorchNPU安装包版本|CANN版本|Python版本|Triton-Ascend版本|
|--|--|--|--|--|--|--|
|v2.10.0-26.3.0|2.10.0|26.3.0|2.10.0.post9|9.3.0|Python3.10.*x*、Python3.11.*x*、Python3.12.*x*、Python3.13.*x*、Python3.14.*x*|v3.6.0|
|v2.11.0-26.3.0|2.11.0|26.3.0|2.11.0.post5|9.3.0|Python3.10.*x*、Python3.11.*x*、Python3.12.*x*、Python3.13.*x*、Python3.14.*x*|无配套版本|
|v2.12.0-26.3.0|2.12.0|26.3.0|2.12.0.post5|9.3.0|Python3.10.*x*、Python3.11.*x*、Python3.12.*x*、Python3.13.*x*、Python3.14.*x*|无配套版本|
|v2.13.0-26.3.0|2.13.0|26.3.0|2.13.0.post2|9.3.0|Python3.10.*x*、Python3.11.*x*、Python3.12.*x*、Python3.13.*x*、Python3.14.*x*|v3.6.0|
|v2.14.0-26.3.0|2.14.0|26.3.0|2.14.0.post2|9.3.0|Python3.10.*x*、Python3.11.*x*、Python3.12.*x*、Python3.13.*x*、Python3.14.*x*|无配套版本|
|v2.15.0-26.3.0|2.15.0|26.3.0|2.15.0.post1|9.3.0|Python3.11.*x*、Python3.12.*x*、Python3.13.*x*、Python3.14.*x*|无配套版本|

## 版本兼容性说明

> [!NOTE]
>
> 表格中“Y”表示兼容。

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
    <th class="tg-amwm" colspan="5">CANN版本</th>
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

## 更新说明

### 新增特性说明

#### 图模式

- **图模式支持FXRT运行时加速**：FXRT为图提供高性能的执行运行时，降低host调度开销；可作为Inductor后端的C++运行时，也可直接驱动FX Graph高效执行；新增GERT模式将图调度固化为模型专属ProgramBody，进行C++代码层级的专项优化（适配PyTorch 2.13.0及以上版本，[PR #49625](https://gitcode.com/Ascend/pytorch/pull/49625)）。
- **Inductor支持CV融合**：构建昇腾亲和的mm/addmm/bmm相关的Triton模板，支持epilogue向后融合；通过切M/N/Batch生成多维tiling；基于Autotune选择最优Kernel（适配PyTorch 2.10.0及PyTorch 2.13.0版本，[PR #47729](https://gitcode.com/Ascend/pytorch/pull/47729)）。
- **GraphTree执行能力与性能优化**：支持多线程编译（闭包缓存TLS化、`warmup`/`capture`串行化，replay不加锁）、`torch.cond`控制流（分支warmup与if-node录制），并识别kernel-free分区跳过空Graph的创建、capture与replay，接入`cudagraph_capture_sizes` allowlist限制动态shape的Graph数量。消除多线程状态串扰与空图开销，显著降低动态shape场景的显存与录制开销（适配PyTorch 2.13.0及以上版本，[PR #48166](https://gitcode.com/Ascend/pytorch/pull/48166)、[PR #48238](https://gitcode.com/Ascend/pytorch/pull/48238)）。
- **图编译输入与内存语义正确性增强**：对`as_strided`、特殊stride、expanded view等self-overlap输入增加storage-copy fallback，修复静默错误结果；输入入口从仅支持int扩展到`torch.Generator`、`DeviceMesh`、`ProcessGroup`、自定义类，打通分布式、RNG与自定义类模型的reduce-overhead；并实现用户可见输出克隆，在换代复用内存池前将存活输出（含alias/view）克隆到池外，避免输出被覆盖（适配PyTorch 2.13.0及以上版本，[PR #48237](https://gitcode.com/Ascend/pytorch/pull/48237)、[PR #48240](https://gitcode.com/Ascend/pytorch/pull/48240)）。
- **GraphTree长稳运行与可观测性提升**：修复重录上限（rerecord limit）失效、mismatch误计数、内存池异步释放假失败、weakref元数据不一致crash等长稳问题；同时将compile_id、mode、function、输入摘要与重录原因贯穿warmup、record、replay、checkpoint全流程，补齐计时点与错误提示。提升反复recompile场景的可靠性，使疑难问题可按compile_id串联定位，且不改变正常执行语义（适配PyTorch 2.13.0及以上版本，[PR #48236](https://gitcode.com/Ascend/pytorch/pull/48236)、[PR #48242](https://gitcode.com/Ascend/pytorch/pull/48242)）。
- **NPUGraph生态对接与上游接口对齐**：开放NPUGraph原生aclmdlRI句柄（`raw_npu_graph_exec()`），客户无需借助ctypes或内部结构即可对接外部ACL接口与工具链；并适配上游`cudagraph_mark_warmup_incomplete`，支持autotune、执行计划变化等非稳态warmup主动再预热一轮，避免非稳态行为被录进Graph。复用上游公开接口、不新增私有API，NPU与CUDA用户代码完全一致，在PyTorch 2.13.0上自动降级、不影响运行（适配PyTorch 2.13.0及以上版本，[PR #49023](https://gitcode.com/Ascend/pytorch/pull/49023)、[PR #49200](https://gitcode.com/Ascend/pytorch/pull/49200)）。

#### 分布式

- **通信支持FP8_E8M0数据类型**：<term>Ascend 950PR&950DT系列产品</term>的非归约类通信算子支持FP8_E8M0数据类型，可使用该数据类型进行低精度通信（适配PyTorch 2.10.0及以上版本，[PR #49096](https://gitcode.com/Ascend/pytorch/pull/49096)）。
- **Flight Recorder社区跟随**：Flight Recorder架构跟随社区主线，支持记录通信执行状态、耗时，并在异常时导出诊断信息，提升分布式通信故障定位能力（适配PyTorch 2.13.0及以上版本，[PR #49320](https://gitcode.com/Ascend/pytorch/pull/49320)）。
- **Watchdog社区跟随**：Watchdog架构跟随社区主线，完善通信超时检测、心跳监控及异步错误处理，提升分布式通信故障感知与处理能力（适配PyTorch 2.13.0及以上版本，[PR #49642](https://gitcode.com/Ascend/pytorch/pull/49642)）。
- **对称内存支持同步信号**：对称内存新增`put_signal`、`wait_signal`和`barrier`接口，支持跨rank信号通知、等待及组内同步，增强对称内存的同步控制能力（适配PyTorch 2.13.0及以上版本，[PR #49882](https://gitcode.com/Ascend/pytorch/pull/49882)）。
- **对称内存支持非阻塞读写**：对称内存新增`npushmem_put_nbi`和`npushmem_get_nbi`接口，支持跨rank非阻塞读写对称内存，提升对称内存场景下的通算掩盖能力（适配PyTorch 2.13.0及以上版本，[PR #48992](https://gitcode.com/Ascend/pytorch/pull/48992)）。

#### APIs

- **自定义API解耦独立（TACO）**：TACO（Torch Ascend Custom Operators）从TorchNPU解耦为独立Whl包发布，用户安装TorchNPU后`import taco`即可使用原`torch_npu.npu_*`自定义算子，代码无需修改，实现official与custom算子各自独立迭代（适配PyTorch 2.10.0及以上版本，[PR #6088](https://gitcode.com/Ascend/op-plugin/pull/6088)）。
- **autocast复用社区注册逻辑**：对齐社区autocast注册逻辑，使NPU侧不再感知上游社区autocast注册列表的变更，降低维护成本（适配PyTorch 2.7.1及以上版本，[PR #48173](https://gitcode.com/Ascend/pytorch/pull/48173)）。
- **NpuExtension支持自动用毕昇编译`.asc`代码**：`torch_npu.utils.cpp_extension.NpuExtension`支持自动使用毕昇并发编译`.asc`代码，降低自定义算子开发门槛（适配PyTorch 2.10.0及以上版本，[PR #6180](https://gitcode.com/Ascend/op-plugin/pull/6180)）。
- **新增`bernoulli_scalar`随机数序列对标H20**：在<term>Ascend 950PR&950DT系列产品</term>上`bernoulli_.scalar`随机数能力对齐社区实现（[PR #6063](https://gitcode.com/Ascend/op-plugin/pull/6063)）。
- **新增`torch.nn.functional.rms_norm`融合算子能力支持**：在<term>Ascend 950PR&950DT系列产品</term>上注册实现`aten::_fused_rms_norm/aten::_fused_rms_norm_backward`，将RMSNorm前向的6个基础算子（pow→mean→add→rsqrt→mul→mul）与反向的多个小算子链各自融合为单个Kernel下发，提升性能（[PR #6132](https://gitcode.com/Ascend/op-plugin/pull/6132)）。
- **新增`nn.TransformerEncoder/Decoder`系列接口**：新增`_transformer_encoder_layer_fwd`、`_nested_tensor_from_mask_left_aligned`和`_nested_tensor_from_mask`三个aten算子的NPU接入；`_native_multi_head_attention`满足条件时优先调用`npu_fusion_attention`融合算子，不满足条件时回退到小算子拼接实现，避免CPU回退带来的开销（适配PyTorch 2.13.0及以上版本、CANN 9.1.0及以上版本，[PR #6092](https://gitcode.com/Ascend/op-plugin/pull/6092)、[PR #6256](https://gitcode.com/Ascend/op-plugin/pull/6256)）。
- **新增`torch._assert_async`能力支持**：`torch._assert_async`在NPU上支持设备侧断言，满足条件时在设备侧调用aclnnAssertAsync，无需每次将数据回传主机同步检查。（适配CANN 9.3.0及以上版本，且仅适配<term>Atlas训练系列产品</term>或<term>Ascend 950PR&950DT系列产品</term>，[PR #6173](https://gitcode.com/Ascend/op-plugin/merge_requests/6173)、[PR #6442](https://gitcode.com/Ascend/op-plugin/merge_requests/6442)）。
- **新增`pdist`/`cdist`二阶梯度支持**：补充`pdist`/`cdist`的二阶求导能力，新增`_pdist_backward`的NPU实现，使`pdist`反向传播支持再次求导；`cdist`反向同步加固。`pdist`等价于x1=x2时`cdist`的上三角部分，将梯度展开为对称矩阵后复用`cdist`反向（适配PyTorch 2.14.0及以上版本，[PR #6086](https://gitcode.com/Ascend/op-plugin/merge_requests/6086)）。
- **新增`torch.linalg.matrix_sqrth`并适配NPU**：求解对称矩阵的主平方根，含反向传播与前向模式求导（JVP），对齐PyTorch 2.14社区新增算子。采用SVD等价实现，仅支持float32（适配PyTorch 2.14.0及以上版本，[PR #6146](https://gitcode.com/Ascend/op-plugin/merge_requests/6146)）。

#### 基础框架

- **libtorch_npu统一C++核心源码**：在源码层面将Python绑定与C++核心实现解耦，使`BUILD_LIBTORCH`和Whl包构建`libtorch_npu.so`时使用同一套C++核心源码（适配PyTorch 2.10.0及以上版本，[PR #48215](https://gitcode.com/Ascend/pytorch/pull/48215)）。
- **NPU Event支持`external`参数**：`torch.npu.Event(external=True)`可在图捕获期间记录和等待外部事件，事件的记录与等待模式须满足NPU的绑定约束（适配PyTorch 2.13.0及以上版本，[PR #48374](https://gitcode.com/Ascend/pytorch/pull/48374)）。
- **NPU缓存分配器支持配置内存分配策略**：新增`PYTORCH_NPU_ALLOC_CONF`的`mem_malloc_policy`配置，支持为非虚拟内存分配选择页大小策略和带宽策略（适配PyTorch 2.10.0及以上版本，[PR #49101](https://gitcode.com/Ascend/pytorch/pull/49101)、[PR #49264](https://gitcode.com/Ascend/pytorch/pull/49264) 等）。
- **Mempool注册支持记录分配顺序**：补齐内存段的`registration_counter`字段，为内存池注册提供按分配顺序排序的信息（适配PyTorch 2.10.0及以上版本，[PR #49124](https://gitcode.com/Ascend/pytorch/pull/49124)、[PR #49123](https://gitcode.com/Ascend/pytorch/pull/49123) 等）。
- **内存快照支持轻量查询**：`memory_snapshot()`和`MemPool.snapshot()`新增`include_traces`参数，可仅查询内存段和内存块状态，跳过历史事件与外部标注（适配PyTorch 2.13.0及以上版本，[PR #49662](https://gitcode.com/Ascend/pytorch/pull/49662)）。
- **内存历史记录支持按需采集**：`_record_memory_history()`支持清空历史、过滤事件、采集全局标注与编译上下文，并可分别控制锁页主机内存（pinned host memory）和NPU内存的记录（适配PyTorch 2.13.0及以上版本，[PR #48045](https://gitcode.com/Ascend/pytorch/pull/48045)、[PR #48148](https://gitcode.com/Ascend/pytorch/pull/48148) 等）。
- **内存快照新增事件时间和元数据**：快照轨迹支持微秒级时间戳`time_us`、调用方元数据`user_metadata`和分配器内部元数据`internal_metadata`（适配PyTorch 2.13.0及以上版本，[PR #48034](https://gitcode.com/Ascend/pytorch/pull/48034)、[PR #49528](https://gitcode.com/Ascend/pytorch/pull/49528) 等）。
- **显存重整OOM提示**：开启`expandable_segments`时，显存重整过程中原先静默处理的临时OOM现在新增显存信息打印`expandable_segments:memory mapping failed with OOM ...`。该提示属于显存分配器正常的缓存回收及重试机制，重试成功后业务可正常运行，无需额外处理（适配PyTorch 2.13.0及以上版本，[PR #48361](https://gitcode.com/Ascend/pytorch/pull/48361)）。
- **NPU跨流访问检查覆盖反向传播和通信**：NPU检查工具（NPU sanitizer）可观察自动求导引擎（autograd engine）与集合通信和点对点通信中的张量访问，帮助定位多流训练中的同步问题（适配PyTorch 2.10.0及以上版本，[PR #50324](https://gitcode.com/Ascend/pytorch/pull/50324)、[PR #50325](https://gitcode.com/Ascend/pytorch/pull/50325) 等）。

#### 开源工程

- **CI流水线切换至GitCode Action**：进一步提升社区协作效率，降低项目接入与维护成本，为开发者提供更透明、更可追溯、更易协作的CI/CD体验（[PR #46233](https://gitcode.com/Ascend/pytorch/pull/46233)）。
- **CI用例选择切换为基于覆盖率的精准选测模式**：依据PR变更内容，结合测试覆盖率关联度筛选用例，减少无效执行，聚焦变更风险，提升约60%用例看护效能与变更回归质量（[PR #49787](https://gitcode.com/Ascend/pytorch/pull/49787)）。

### 性能优化

#### 图模式

- **Inductor支持ComboKernel**：对相互独立、无数据依赖的多个算子，做水平融合；一次下发，减少Kernel Launch次数，避免算力浪费（适配PyTorch 2.10.0及PyTorch 2.13.0版本，[PR #49271](https://gitcode.com/Ascend/pytorch/pull/49271)）。
- **Inductor DVM后端支持分层编译缓存**：支持Dynamo预编译package、AOTAutograd和FXGraph编译产物的持久化与跨进程复用，补齐FX fallback子图及常量恢复、延迟反向编译的配置上下文管理和运行环境兼容性校验，减少重复编译开销。相比冷编译，caching_precompile编译耗时降低96%。相比fx_graph_cache，caching_precompile编译耗时降低84%（适配PyTorch 2.10.0及以上版本，[PR #49420](https://gitcode.com/Ascend/pytorch/pull/49420)）。
- **图模式支持FakeTensor Dispatch Cache**：图模式（含DVM路径）启用FakeTensor Dispatch Cache，对满足缓存条件的fake-op分发结果按key复用，避免重复执行meta kernel，降低`torch.compile`的追踪开销，使2层Transformer的DVM编译加快约11%（适配PyTorch 2.10.0及以上版本，[PR #48706](https://gitcode.com/Ascend/pytorch/pull/48706)）。

#### 分布式

**gather通信显存优化**：优化内存申请方式，将大量小张量的独立显存申请改为统一申请，减少因显存对齐产生的开销（适配PyTorch 2.10.0及以上版本，[PR #49830](https://gitcode.com/Ascend/pytorch/pull/49830)）。

#### APIs

- **rms_norm融合算子性能提升**：前向将6个基础算子融合为1个Kernel，在LLM典型形状（bf16/fp32）下，端到端前向性能提升1.76倍，前向与反向整体提升3.00倍（适配PyTorch 2.9.0及以上版本，新增适配<term>Ascend 950PR&950DT系列产品</term>，[PR #6132](https://gitcode.com/Ascend/op-plugin/pull/6132)）。
- **`nn.TransformerEncoder/Decoder`快速路径支持**：优先调用融合算子实现，兼容回退小算子拼接实现，避免CPU回退带来的额外开销（适配PyTorch 2.13.0及以上版本，[PR #6092](https://gitcode.com/Ascend/op-plugin/pull/6092)、[PR #6256](https://gitcode.com/Ascend/op-plugin/pull/6256)）。
- **原生`torch._grouped_mm`算子NPU适配**：不再回退到CPU执行逐组mm循环拼接，改由融合Kernel完成分组矩阵乘，支持M轴分组、K轴分组及多种输入组合，覆盖MoE场景常见形态；相比逐组mm实现，前向性能提升1.5倍、反向提升1.1倍（适配PyTorch 2.10.0及以上版本，[PR #6088](https://gitcode.com/Ascend/op-plugin/pull/6088)）。
- **TaskQueue释放线程按需启动**：开启TaskQueue后，Repository初始化不再无条件创建异步释放线程，纯opapi场景避免释放线程空转轮询带来的无效CPU消耗，首个aclop任务按需创建释放线程并恢复原有异步释放路径（适配PyTorch 2.7.1及以上版本，[PR #46370](https://gitcode.com/Ascend/pytorch/pull/46370)）。
- **修复clamp/hardtanh整型标量边界越界问题**：修复NPU上整型张量调用`clamp`/`hardtanh`时传入越界标量边界导致静默溢出、结果与CPU不一致的问题。修复行为按PyTorch版本对齐上游语义：PyTorch 2.15.0起，无害越界按饱和处理、有害越界直接报错；更早版本则与该版本的CPU/CUDA行为保持一致（适配PyTorch 2.7.1及以上版本，[PR #6397](https://gitcode.com/Ascend/op-plugin/pull/6397)、[PR #6443](https://gitcode.com/Ascend/op-plugin/pull/6443)）。

#### 基础框架

- **降低NPU Event等待期间的锁竞争**：事件提交前暂停高频检查，减少收发任务批处理（`batch_isend_irecv`）中等待线程与事件记录线程的争锁（适配PyTorch 2.10.0及以上版本，[PR #51108](https://gitcode.com/Ascend/pytorch/pull/51108) 等）。
- **降低频繁查询内存统计时的主机内存滞留**：消除`memory_stats()`和`host_memory_stats()`内部的闭包引用环，减少垃圾回收（GC）关闭或延后时统计结果的滞留（适配PyTorch 2.13.0及以上版本，[PR #48729](https://gitcode.com/Ascend/pytorch/pull/48729)）。

### 关键特性变更

#### 图模式

无

#### 分布式

**通信域分级建链默认开启**：分级建链功能从默认关闭改为默认开启，大规模集群下通信域建链方式可能发生改变；依赖原建链时序的集群脚本需注意初始化阶段的行为差异（适配PyTorch 2.10.0及以上版本，[PR #48869](https://gitcode.com/Ascend/pytorch/pull/48869)）。

#### APIs

无

#### 基础框架

无

#### 开源工程

无

### 接口变更说明

本章节的接口变更说明包括新增、修改、废弃和删除。接口变更只体现代码层面的修改，不包含文档本身在语言、格式、链接等方面的优化改进。

- 新增：表示此次版本新增的接口。
- 修改：表示本接口相比于上个版本有修改。
- 废弃：表示该接口自作出废弃声明的版本起停止演进，且在声明一年后可能被移除。
- 删除：表示该接口在此次版本被移除。

各接口的具体变更内容（函数原型、参数说明、调用示例等）请参考《[自定义API](https://gitcode.com/Ascend/op-plugin/blob/26.3.0/docs/zh/custom_APIs/menu_Pytorch_API.md)》和《[原生API](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/zh/api/native_api/_menu_pt_native_apis.md)》文档，本表不再重复描述。

TorchNPU原生API变更汇总：

| 变更版本 | 类名/API原型 | 变更类别 | CANN依赖版本说明 |
|---|---|---|---|
| PyTorch 2.10.0 | aten::_fused_rms_norm | 新增 | 依赖CANN 9.1.0及以上版本 |
| PyTorch 2.10.0 | aten::_fused_rms_norm_backward | 新增 | 依赖CANN 9.1.0及以上版本 |
| PyTorch 2.10.0 | aten::_transformer_encoder_layer_fwd | 新增 | 依赖CANN 9.1.0及以上版本 |
| PyTorch 2.10.0 | aten::_nested_tensor_from_mask_left_aligned | 新增 | 不依赖特定的CANN版本 |
| PyTorch 2.10.0 | aten::_nested_tensor_from_mask | 新增 | 不依赖特定的CANN版本 |
| PyTorch 2.10.0 | torch._assert_async | 新增 | 依赖CANN 9.3.0及以上版本 |
| PyTorch 2.14.0、2.15.0 | torch._pdist_backward | 新增 | 不依赖特定的CANN版本 |
| PyTorch 2.14.0、2.15.0 | torch.linalg.matrix_sqrth | 新增 | 不依赖特定的CANN版本 |
| PyTorch 2.10.0 | torch.nn.GRU（动态序列长度） | 修改 | 不依赖特定的CANN版本 |
| PyTorch 2.10.0 | torch.nn.functional.rms_norm | 修改 | 依赖CANN 9.1.0及以上版本 |
| PyTorch 2.10.0 | torch.autocast | 修改 | 不依赖特定的CANN版本 |
| PyTorch 2.10.0 | torch._grouped_mm | 修改 | 不依赖特定的CANN版本 |

> [!NOTE]
>
> 除表中单独列出适用版本的接口外，PyTorch 2.11.0、2.12.0、2.13.0、2.14.0和2.15.0的接口变更与PyTorch 2.10.0相同。

TorchNPU自定义API变更汇总：

| 变更版本 | 类名/API原型 | 变更类别 | CANN依赖版本说明 |
|---|---|---|---|
| PyTorch 2.10.0 |（beta）torch_npu.distributed.functional_all_reduce | 新增 | 依赖CANN 9.3.0版本 |
| PyTorch 2.10.0 | torch_npu.npu_grouped_matmul | 修改 | 不依赖特定的CANN版本 |
| PyTorch 2.10.0 | torch_npu.profiler._ExperimentalConfig | 修改 | 依赖CANN 9.3.0版本 |

> [!NOTE]
>
> 除表中单独列出适用版本的接口外，PyTorch 2.11.0、2.12.0、2.13.0、2.14.0和2.15.0的接口变更与PyTorch 2.10.0相同。

### 已解决问题

#### 图模式

- 修复了autocast模式下图模式编译Triton kernel失败的问题：将`triton_kernel_wrapper_mutation`穿透AutocastPrivateUse1（[PR #50429](https://gitcode.com/Ascend/pytorch/pull/50429)）。
- 修复了动态shape场景下布尔索引后接`contiguous()`时对符号尺寸误立数据相关guard导致编译失败的问题（[PR #50192](https://gitcode.com/Ascend/pytorch/pull/50192)）。

#### 分布式

修复了`batch_isend_irecv`部分场景中下发时间长的问题：`batch_isend_irecv`与`sync`同时调用时存在锁抢占，导致下发时间异常增加（[PR #51107](https://gitcode.com/Ascend/pytorch/merge_requests/51107)）。

#### APIs

- 修复了`nn.TransformerEncoder`前向依赖的`_transformer_encoder_layer_fwd`算子因无NPU实现导致报错的问题（[PR #6092](https://gitcode.com/Ascend/op-plugin/pull/6092)、[PR #6256](https://gitcode.com/Ascend/op-plugin/pull/6256)）。
- 修复了PyTorch 2.10.0版本gmm API仍采用小算子拼接实现、与融合算子路径不一致的问题（[PR #6088](https://gitcode.com/Ascend/op-plugin/pull/6088)）。

#### 基础框架

- 修复了内存分配重试成功后仍报告OOM的问题（适配PyTorch 2.10.0及以上版本，[PR #48965](https://gitcode.com/Ascend/pytorch/pull/48965)、[PR #48966](https://gitcode.com/Ascend/pytorch/pull/48966)、[PR #48967](https://gitcode.com/Ascend/pytorch/pull/48967)、[PR #48361](https://gitcode.com/Ascend/pytorch/pull/48361)、[Issue #5258](https://gitcode.com/Ascend/pytorch/issues/5258)、[Issue #5578](https://gitcode.com/Ascend/pytorch/issues/5578)）。
- 修复了共享同一底层存储的不同数据类型视图深拷贝失败的问题（适配PyTorch 2.10.0及以上版本，[PR #48429](https://gitcode.com/Ascend/pytorch/pull/48429)、[PR #48430](https://gitcode.com/Ascend/pytorch/pull/48430)、[PR #48442](https://gitcode.com/Ascend/pytorch/pull/48442)、[PR #48033](https://gitcode.com/Ascend/pytorch/pull/48033)、[Issue #5378](https://gitcode.com/Ascend/pytorch/issues/5378)）。
- 修复了多流图回放（replay）时因侧流分配未纳入图内存池而访问失效地址的问题（适配PyTorch 2.13.0及以上版本，[PR #49380](https://gitcode.com/Ascend/pytorch/pull/49380)、[Issue #5933](https://gitcode.com/Ascend/pytorch/issues/5933)）。

#### 开源工程

无

### 遗留问题

**问题1**：开启OOM快照后主机内存持续增长

  - **问题现象**：设置`OOM_SNAPSHOT_ENABLE=1`后，分配器会在首次NPU操作时启动无上限的事件记录，可能导致主机内存持续增长。

  - **修复进展**：该问题已在PyTorch 2.13.0版本上报告，修复PR暂未核实（[Issue #6625](https://gitcode.com/Ascend/pytorch/issues/6625)）。

**问题2**：PyTorch 2.10.0版本至PyTorch 2.15.0版本host bound网络性能回退（上游社区问题）

  - **问题现象**：原生PyTorch 2.9.0版本至PyTorch 2.10.0版本之间有一次大规模重构（[PR #163394](https://github.com/pytorch/pytorch/pull/163394)、[PR #167564](https://github.com/pytorch/pytorch/pull/167564)，commit `2b5eabc74b1`），自PyTorch 2.10.0版本起C++侧持有Python侧的全局解释器锁（GIL），导致阻塞。

  - **问题影响**：部分host bound网络（如YOLO、自动驾驶领域网络，包括适配DrivingSDK的相关网络）性能下降10%以上。

  - **问题现状**：上游已通过[PR #207358](https://github.com/pytorch/pytorch/pull/207358)修复该问题。PyTorch 2.10.0版本至2.15.0版本仍受影响，2.16.0版本是否包含该修复尚未确定，2.17.0版本计划包含该修复。

  - **计划方案**：TorchNPU计划于2027年第一季度发布补丁，在PyTorch 2.10.0至2.15.0版本上规避该问题。

**问题3**：Whl包内`libtorch_npu.so`的C++/Python依赖混合

  - **问题现象**：当前Whl包内的`libtorch_npu.so`包含Python依赖；启用`BUILD_LIBTORCH`构建出的纯C++版`libtorch_npu.so`与其同名，但符号不同。

  - **问题影响**：同一进程内两种方式构建的`libtorch_npu.so`不兼容；同名so重复加载时只会复用首次加载的库。

  - **计划方案**：为准备动态库拆分，TorchNPU 26.3.0版本新增了部分`libtorch_npu`对外接口。为与PyTorch社区的接口开放策略保持一致，这些接口可能在后续版本中收回，建议开发者使用社区正式公开的libtorch对外接口。当前暂时保留原有链接行为；拆分完成后，`libtorch_npu.so`将不再直接链接`libtorch_python.so`，建议开发者提前在编译脚本中显式链接该库。具体方案请参考[libtorch_npu Python/C++解耦](https://gitcode.com/Ascend/pytorch/issues/5663)。

**问题4**：使用DTensor进行分布式训练时主机内存可能持续增长（PyTorch社区上游问题）

  - **问题现象**：使用PyTorch 2.10.0、2.11.0或2.12.0进行DTensor分布式训练时，训练进程的主机内存占用可能随训练步数持续增长。

  - **问题根因**：该问题源于PyTorch原生DTensor实现，无需加载TorchNPU即可触发。构造或重算`OpSchema`比较键时，若`bool(schema_info)`的结果为`False`（例如`schema_info`为`None`），或`schema_info.static_kwargkey`为`None`，PyTorch会进入[二元组分支](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/autograd/python_variable.cpp#L1732-L1799)。该分支将`args_to_hash_tup.release().ptr()`传给`PyTuple_Pack()`。`release()`本身不增加引用计数，但会使C++局部对象在析构时不再释放原有引用。`PyTuple_Pack()`为比较键新增一份引用，不接管原有引用。因此，比较键销毁后，参数元组仍多留一份引用，元组引用的`DTensorSpec`等对象也可能无法释放。

  - **问题影响**：可能受影响的场景包括FSDP2、原生张量并行（TP）和使用DTensor表示专家权重的专家并行（EP）等。是否触发取决于算子是否进入上述二元组分支。不同的优化器和参数更新方式可能影响触发频率及每次泄漏的内存量。

  - **计划方案**：针对上述受影响版本，TorchNPU不单独移植修复或提供规避补丁。PyTorch 2.13.0版本中已包含上游修复[PR #181792](https://github.com/pytorch/pytorch/pull/181792)。修复后直接调用`args_to_hash_tup.ptr()`获取指针，局部对象析构时会自动释放原有引用。建议升级至PyTorch 2.13.0或更高版本，并根据[版本配套表](https://gitcode.com/Ascend/pytorch/blob/master/COMPATIBILITY.md)安装配套的TorchNPU。

## 升级影响

### 升级过程中对现行系统的影响

- 对业务的影响

    软件版本升级过程中会导致业务中断。

- 对网络通信的影响

    对通信无影响。

### 升级后对现行系统的影响

无

## 版本配套文档

|文档名称|内容简介|更新说明|
|---|---|---|
|《[安装指南](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download)》|提供在昇腾设备安装PyTorch框架训练环境，以及升级、卸载等操作。|&#8226; 新增适配PyTorch 2.15.0。<br>&#8226; 下线PyTorch 2.7.1和2.9.0版本的安装指导。<br>&#8226; 新增“编译TorchNPU安装包共享库”章节。|
|《[TorchNPU概述](./user_guide/product_overview.md)》|TorchNPU插件是基于昇腾的深度学习适配框架，使昇腾NPU可以支持PyTorch框架，为PyTorch框架的使用者提供昇腾AI处理器的超强算力。|无更新。|
|《[快速入门](../zh/user_guide/quick_start.md)》|提供了一个简单的模型迁移样例，采用了最简单的自动迁移方法，帮助用户快速体验GPU模型脚本迁移到昇腾NPU上的流程。|无更新。|
|《[Torch.compile](./user_guide/torch_compile/overview.md)》|通过“动态图捕获+静态图优化+高效代码生成”的方式显著加速模型训练和推理任务。|&#8226; 新增动态shape章节。<br>&#8226;“编译后端”章节新增“FXRT”子章节。|
|《[Torch.export](./user_guide/torch_export/overview.md)》|是PyTorch提供的AOT（Ahead-of-Time，提前编译）模型导出接口，接收nn.Module和示例输入，将模型转换为可序列化的静态计算图（ExportedProgram）。|新增《torch.export》文档。|
|《[配套软件库](./user_guide/libraries.md)》|为TorchNPU提供扩展能力的配套软件库。|新增TACO、TorchAO Ascend、TorchTitan Ascend三个自研插件。|
|《[故障处理](./user_guide/troubleshooting/troubleshooting_process.md)》|以开发者在执行推理、训练过程中可能遇到的各类异常故障现象为入口，提供自助式问题定位、问题处理方法，方便开发者快速定位并解决故障。|&#8226;“故障案例集”章节更新“HCCL超时”案例的错误码参考文档。<br>&#8226;“故障处理流程”章节补充故障处理流程示意图说明。 |
|《[原生API](./api/native_api/pytorch_2-15-0/overview.md)》|提供PyTorch 2.15.0/2.14.0/2.13.0/2.12.0/2.11.0/2.10.0版本原生API在昇腾设备上的支持情况。|&#8226; 下线PyTorch 2.7.1和PyTorch 2.9.0版本的原生API支持清单。<br>&#8226; 新增PyTorch 2.15.0版本的原生API支持清单。 |
|《[自定义API](https://gitcode.com/Ascend/op-plugin/blob/26.3.0/docs/zh/custom_APIs/overview.md)》|提供TorchNPU自定义API的函数原型、功能说明、参数说明与调用示例等。|&#8226; 新增适配PyTorch 2.15.0版本。<br>&#8226; 具体接口变更请参考[接口变更说明](#接口变更说明)。|
|《[环境变量](./api/environment_variable/env_variable_list.md)》|在TorchNPU训练和在线推理过程中可使用的环境变量。|&#8226;“设备初始化与管理”章节新增“TORCH_DEVICE_BACKEND_AUTOLOAD”和“（beta）ACL_STREAM_TIMEOUT”。<br>&#8226;“分布式通信与诊断”章节新增“TORCH_HCCL_ENABLE_MONITORING”、“TORCH_HCCL_DUMP_ON_TIMEOUT”、“TORCH_FR_BUFFER_SIZE”等18个超时监控与故障记录（含Flight Recorder）相关环境变量。<br>&#8226;“图编译（torch.compile / Inductor）”章节新增“TORCH_NPU_FXRT_EXECUTOR”。|
|《[内存管理](./developer_notes/memory_management/memory_resource_overview.md)》|TorchNPU在内存管理方面构建了一套完整的体系，既深度集成了PyTorch原生的内存管理机制，又针对昇腾NPU硬件特性提供了多项独有的优化能力。|&#8226;“概述”章节重构为“PyTorch原生层”、“NPU设备内存分配层”和“NPU特性优化层”三层架构，并新增TorchNPU内存管理功能表和原生PyTorch内存功能复用表。<br>&#8226;“内存快照”章节新增事件时间戳说明，“自定义内存分配器”章节新增CANN运行时分配器完整样例。|
|《[分布式](./developer_notes/distributed/distributed_overview.md)》|支持的核心特性，涵盖并行策略、分片原语、通信策略、分布式启动与容错等关键能力，并说明各项特性在NPU上的使用方式以及和原生PyTorch的异同。|&#8226;“并行策略”章节新增“TP并行策略”和“PP并行策略”子章节。<br>&#8226;“通信策略”章节新增“HCCL对称内存池”和“NPUSHMEM对称内存”子章节。|
|《[算子下发](../zh/developer_notes/operator_dispatch/automatic_core_binding.md)》|通过自动绑核、Stream级TaskQueue并行下发和编译优化，全面提升TorchNPU下发及程序运行性能。|&#8226;“自动绑核”章节补充NPU业务绑核区间说明和自定义线程CPU亲和性管理指导。<br>&#8226;“TaskQueue并行下发”章节补充Stream级并行下发的性能影响与绑核限制说明。 |
|《[NPUGraph](./developer_notes/npugraph.md)》|NPUGraph是一种在Eager Mode（单算子执行模式）下使用的静态图捕获技术，将一系列NPU内核定义并封装为一个单元（即操作图），通过单一CPU操作启动多个NPU操作，从而减少启动开销。|新增<term>Ascend 950PR&950DT系列产品</term>场景下tiling下沉说明与示例。|
|《[故障诊断](./developer_notes/fault_diagnosis/feature_value_detection.md)》|在不影响大模型训练性能和精度的前提下，通过基于通信流的静默数据错误特征值检测技术，实现精度问题的快速稳定识别。|&#8226; 新增“飞行记录器”章节，包含记录配置、触发转储、离线分析及原始数据字段说明。<br>&#8226;“WatchDog”章节重构，明确WatchDog、心跳监控线程和飞行记录器的职责划分，异步错误处理策略由2种扩展为4种，并新增超时分类和常见日志排查说明。 |
|《[自定义算子适配开发](./developer_notes/custom_operator_adaptation/opplugin_operator_adaptation/adaptation_overview_opplugin.md)》|基于OpPlugin插件或C++ extensions的方式编写并调用自定义算子。|无更新。|
|《[TorchAir](https://gitcode.com/Ascend/torchair/blob/26.3.0/docs/zh/overview.md)》|作为昇腾TorchNPU的图模式能力扩展库，提供昇腾设备亲和的torch.compile图模式后端，实现PyTorch网络在昇腾NPU上的图模式推理加速和优化。|&#8226; 支持捕获torch.cond（支持PyTorch 2.12.0及以上版本，cond分支不参与SuperKernel融合）。<br>&#8226; cond分支算子支持参数动态更新、免重捕获，配套新增skip-recapture-validation选项。<br>&#8226; 支持torch.while_loop入图。<br>&#8226; 明确不支持集合通信与RNG算子。<br>&#8226; 新增静态编译核数配置选项（compiler_config、static_kernel_compile）。<br>&#8226; 静态编译支持显式指定Gloo通信组（static_kernel_compile）。|
|《[安全声明](./reference/security_statement.md)》|提供了TorchNPU、OpPlugin、TorchAir和Ascend Extension for TensorPipe组件的软件版本、系统加固要求、安全配置（数据存储、调试接口、运行环境等）、权限配置、防火墙等设置。|例行更新。|

## 病毒扫描结果

|防病毒软件名称|防病毒软件版本|病毒库版本|扫描时间|扫描结果|
|---|---|---|---|---|
|QiAnXin|8.0.5.5260|2026-11-27 08:00:00.0|2026-11-28|无病毒，无恶意|
|Kaspersky|12.0.0.6672|2026-11-27 10:12:00.0|2026-11-28|无病毒，无恶意|
|Bitdefender|7.5.1.200224|7.100857|2026-11-28|无病毒，无恶意|

## 漏洞修补列表

无

|文档版本|发布日期|修改说明|
|--|--|--|
|01|2026-12-15|第一次正式发布TorchNPU 26.3.0版本。|
