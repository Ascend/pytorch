# 概述

本文档介绍TorchNPU在分布式训练场景下支持的核心特性，涵盖并行策略、分片原语、通信策略、分布式启动与容错等关键能力，并说明各项特性在NPU上的使用方式以及和原生PyTorch的异同。

## 并行策略

TorchNPU完整继承了PyTorch的并行策略，这些高层API可直接组合到现有模型中。以下并行策略在TorchNPU环境下均可使用，后端统一切换为HCCL。

|名称|介绍|适配说明|
|--|--|--|
|**DistributedDataParallel（DDP）**|分布式数据并行策略，模型在每个进程上保存完整副本，每个进程处理不同数据分片，梯度通过AllReduce同步。TorchNPU提供与原生PyTorch一致的DDP能力，API使用方式与原生一致。|通用设计思路请参见[PyTorch DDP教程](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html)，NPU环境下的具体操作与注意事项请参见[DDP并行策略](parallelism_strategy/ddp_introduction.md)。|
|**FullyShardedDataParallel（FSDP/FSDP2）**|全分片数据并行策略，将模型参数、梯度、优化器状态分片到多个设备上，降低单卡显存需求。TorchNPU提供与原生PyTorch一致的FSDP能力，API使用方式与原生一致。|通用设计思路请参见[PyTorch FSDP教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)，NPU环境下的具体操作与注意事项请参见[FSDP分片并行策略](parallelism_strategy/fsdp_introduction.md)。|
|**Tensor Parallelism（TP）**|张量并行策略，将带权重的层（如Linear、Attention）沿特定维度切分到多个设备上并行计算。TorchNPU提供与原生PyTorch一致的TP能力，API使用方式与原生一致。|通用设计思路请参见[PyTorch TP教程](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html)，NPU环境下的具体操作与注意事项请参见[TP并行策略](parallelism_strategy/tp_introduction.md)。|
|**Pipeline Parallelism（PP）**|流水线并行策略，将模型按层切分为多个stage，每个stage分配到不同设备，微批次流水线执行。TorchNPU提供与原生PyTorch一致的PP能力，API使用方式与原生一致。|通用设计思路请参见[PyTorch PP教程](https://docs.pytorch.org/tutorials/intermediate/pipelining_tutorial.html)，NPU环境下的具体操作与注意事项请参见[PP并行策略](parallelism_strategy/pp_introduction.md)。|

## 分片原语

`DTensor`和`DeviceMesh`是构建并行策略的基础组件，用于在N维进程组上表达张量的分片和复制关系。

|名称|介绍|适配说明|
|--|--|--|
|**DTensor**|表示分片或复制的分布式张量，记录数据在多卡上的分布方式（整卡复制`Replicate`或按维度切分`Shard`）。开发者可将其视为普通`Tensor`进行操作，跨卡的数据搬运由框架在需要时自动完成。TorchNPU提供与原生PyTorch一致的DTensor能力，API使用方式与原生一致。|具体请参见[PyTorch DTensor API 参考](https://docs.pytorch.org/docs/2.15/distributed.tensor.html)。|
|**DeviceMesh**|一种分布式通信域的抽象，将加速器集群拓扑表示为一个多维数组，并管理其背后对应的ProcessGroup实例。它支撑多维并行组合（如TP+PP+DP的3D并行），为上层提供统一的设备视图与通信接口。TorchNPU只需设置`device_type="npu"`，其余与原生一致。|具体请参见[PyTorch DeviceMesh教程](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html)。|

## 分布式启动与容错

在分布式训练中，启动器负责协调多机多卡任务的初始化与容错。以下介绍了PyTorch社区的标准启动器`torchrun`，以及在TorchNPU上针对大规模集群提供的增强工具与稳定性机制。

|名称|介绍|适配说明|
|--|--|--|
|**torchrun**|PyTorch原生启动器，TorchNPU支持与原生相同的使用方法。|具体使用方式与参数配置请参见[PyTorch torchrun](https://docs.pytorch.org/docs/2.15/elastic/run.html)。|
|**torch_npu_run**|TorchNPU推荐启动器，是`torchrun`在NPU芯片上的大集群改进版，支持分层建链，大幅提升了大规模集群的启动速度。推荐在大规模场景下优先使用。|具体使用方式与参数配置请参见[torch_npu_run](./startup_and_fault_tolerance/torch_npu_run.md)。|
|**Watchdog机制**|TorchNPU提供的一种集合通信监控机制。在不影响训练性能的前提下快速检测并报告通信错误，显著缩短故障检测时间。|具体使用方式与参数配置请参见[Watchdog](../fault_diagnosis/watchdog.md)。|
|**分布式Checkpoint**|支持在分布式训练中保存和恢复模型。TorchNPU提供与PyTorch一致的能力，API使用方式与原生一致。|使用方法请参见[PyTorch 分布式checkpoint](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html)。|

## 通信策略

PyTorch分布式通信层（C10D）提供了集合通信API（如all_reduce、all_gather）和点对点通信API（如send、isend），这些API在TorchNPU环境下通过HCCL后端提供相同的语义。

|名称|介绍|适配说明|
|--|--|--|
|**HCCL通信后端**|TorchNPU分布式训练的集合通信库，接口语义与原生NCCL一致，支持AllReduce、Broadcast、AllGather、ReduceScatter等操作。|原生通信接口请参见[NCCL 通信说明](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html)，NPU环境下的具体操作与注意事项请参见[HCCL集合通信库](https://gitcode.com/cann/hccl/blob/9.2.0/docs/zh/user_guide/hccl_intro.md)。|
|**集合通信API**|通过`torch.distributed`接口在通信后端`backend="hccl"`下使用AllReduce、Broadcast、AllGather、ReduceScatter等，使用方式与原生一致。|请参见原生[PyTorch 集合通信](https://pytorch.org/docs/stable/distributed.html)掌握集合通信使用方法。|
|**点对点通信API**|通过`torch.distributed`接口在通信后端`backend="hccl"`下使用send、isend、recv、irecv等，使用方式与原生一致。|请参见原生[PyTorch P2P通信](https://pytorch.org/docs/stable/distributed.html#torch.distributed.send)掌握P2P通信使用方法。|
|**Ranktable建链**|TorchNPU提供的一种集群建链机制。通过`RANK_TABLE_FILE`环境变量指定JSON格式的rank映射文件，预置各rank的IP和设备信息，跳过默认协商流程直接建链。|技术细节与注意事项请参见[ranktable建链](./communication_strategy/ranktable_link_setup.md)。|
|**Scalable RootInfo分级建链**|TorchNPU在默认RootInfo协商路径上提供的扩展，满足使用条件时默认开启，可通过`TORCH_HCCL_RANKS_PER_ROOT=-1`关闭。大规模通信域可以划分为多个连续且均衡的group，由多个root分别承担RootInfo协商工作，降低单root的建链压力。|配置方法与使用约束请参见[Scalable RootInfo分级建链](./communication_strategy/scalable_rootinfo_link_setup.md)。|
|**HCCL对称内存池**|使用HCCL分配器管理通信缓冲区，并将内存池注册到通信域。|使用方法请参见[HCCL对称内存池](./communication_strategy/hccl_mem_pool.md)。|
|**NPUSHMEM对称内存**|在进程组对称内存上提供单边put/get（含nbi非阻塞与quiet等待）整块数据搬运，并支持通过句柄将对端内存或信号区映射为`Tensor`直接读写（`get_buffer`、`get_signal_pad`）以及在NPU流上进行跨rank信号同步（`put_signal`、`wait_signal`、`barrier`）。|使用方法请参见[NPUSHMEM对称内存](./communication_strategy/npushmem_ops.md)。|

## 基础设施与工具

分布式训练除并行策略外，还依赖数据加载、环境初始化等基础设施与工具的支撑。以下工具在TorchNPU上的用法与原生PyTorch保持一致。

|名称|介绍|适配说明|
|--|--|--|
|**DistributedSampler**|确保分布式训练过程中每个进程加载不同的数据子集。TorchNPU提供与PyTorch一致的用法。|基础用法请参见[PyTorch DistributedSampler](https://pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler)。|
|**分布式环境初始化**|TorchNPU提供与PyTorch一致的使用方法，只需要更换后端为`hccl`即可调用`dist.init_process_group(backend="hccl")`进行初始化。|基础用法请参见[PyTorch init_process_group](https://pytorch.org/docs/stable/distributed.html#torch.distributed.init_process_group)。|

## 参数配置

HCCL通信域的通信行为支持通过参数进行配置。以下介绍通过`pg_options`为不同通信域配置HCCL参数的方式，可按通信域进行差异化调优。

|名称|介绍|适配说明|
|--|--|--|
|**通过pg_options配置HCCL通信域参数**|TorchNPU支持通过`pg_options`为不同的通信域配置HCCL参数（如`hccl_buffer_size`、`group_name`等），相比于环境变量的进程级统一设置，该特性可按照通信域进行差异化调优，为通信效率和显存占用的优化提供更细粒度的控制能力。|支持的参数与使用样例请参见[参数配置](./parameter_configuration/setting_HCCL_communicator_parameter.md)。|

## 如何选择并行策略

参考以下通用指南，便于确定使用哪种并行策略：

- **模型能单卡容纳，需要多卡加速**：使用**DDP**。配合`torchrun`启动多进程。如果数据加载成为瓶颈，使用`DistributedSampler`确保各进程数据不重叠，从而有效避免算力浪费，最大化数据加载与计算的并行效率。

- **模型无法单卡容纳**：使用**FSDP**。将参数、梯度、优化器状态分片到多个设备上。

- **FSDP达到扩展瓶颈**：叠加**TP**或**PP**，组成多维并行（2D/3D并行）。使用`DeviceMesh`组织多维通信域，`DTensor`表达张量分片关系。

- **大规模多节点训练**：使用**torch_npu_run**替代`torchrun`。
