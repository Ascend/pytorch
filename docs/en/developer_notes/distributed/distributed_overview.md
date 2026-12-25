# Overview

This document describes the core features supported by TorchNPU in distributed training scenarios, covering key capabilities such as parallel strategies, sharding primitives, communication strategies, and distributed startup and fault tolerance, and explains how each feature is used on the NPU and the differences from native PyTorch.

## Parallelism Strategies

TorchNPU fully inherits PyTorch's parallel strategies, and these high-level APIs can be directly combined into existing models. The following parallel strategies are all available in the TorchNPU environment, with the backend uniformly switched to HCCL.

| Name | Introduction | Adaptation Notes |
|--|--|--|
|**DistributedDataParallel (DDP)**|A distributed data parallel strategy in which each process holds a complete replica of the model, each process processes different data shards, and gradients are synchronized through AllReduce. TorchNPU provides DDP capabilities consistent with native PyTorch, and the APIs are used in the same way as native ones.|For the general design, see the [PyTorch DDP Tutorial](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html). For specific operations and precautions in the NPU environment, see the [DDP Parallel Strategy](parallelism_strategy/ddp_introduction.md).|
|**FullyShardedDataParallel (FSDP/FSDP2)**|A fully sharded data parallel strategy that shards model parameters, gradients, and optimizer states across multiple devices to reduce the memory requirement of a single card. TorchNPU provides FSDP capabilities consistent with native PyTorch, and the APIs are used in the same way as native ones.|For the general design, see the [PyTorch FSDP Tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html). For specific operations and precautions in the NPU environment, see the [FSDP Sharded Parallel Strategy](parallelism_strategy/fsdp_introduction.md).|
|**Tensor Parallelism (TP)**|A tensor parallel strategy that shards layers with weights (such as Linear and Attention) along a specific dimension across multiple devices for parallel computation. TorchNPU provides TP capabilities consistent with native PyTorch, and the APIs are used in the same way as native ones.|For the general design, see the [PyTorch TP Tutorial](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html). For specific operations and precautions in the NPU environment, see the [TP Parallel Strategy](parallelism_strategy/tp_introduction.md).|
|**Pipeline Parallelism (PP)**|A pipeline parallel strategy that splits the model by layers into multiple stages, assigns each stage to a different device, and executes micro-batches in a pipeline. TorchNPU provides PP capabilities consistent with native PyTorch, and the APIs are used in the same way as native ones.|For the general design, see the [PyTorch PP Tutorial](https://docs.pytorch.org/tutorials/intermediate/pipelining_tutorial.html). For specific operations and precautions in the NPU environment, see the [PP Parallel Strategy](parallelism_strategy/pp_introduction.md).|

## Sharding Primitives

`DTensor` and `DeviceMesh` are the basic components for building parallel strategies. They are used to express the sharding and replication relationships of tensors on an N-dimensional process group.

| Name | Introduction | Adaptation Notes |
|--|--|--|
|**DTensor**|Represents a distributed tensor that is sharded or replicated, recording how data is distributed across multiple cards (whole-card replication `Replicate` or dimension-wise splitting `Shard`). Developers can treat it as an ordinary `Tensor`, and cross-card data movement is automatically completed by the framework when needed. TorchNPU provides DTensor capabilities consistent with native PyTorch, and the APIs are used in the same way as native ones.|For details, see the [PyTorch DTensor API Reference](https://docs.pytorch.org/docs/2.15/distributed.tensor.html).|
|**DeviceMesh**|An abstraction of a distributed communicator that represents the accelerator cluster topology as a multidimensional array and manages the corresponding ProcessGroup instances behind it. It supports multidimensional parallelism combinations (such as 3D parallelism of TP+PP+DP) and provides a unified device view and communication interface for upper layers. For TorchNPU, you only need to set `device_type="npu"`; the rest is consistent with native PyTorch.|For details, see the [PyTorch DeviceMesh Tutorial](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html).|

## Distributed Startup and Fault Tolerance

In distributed training, the launcher is responsible for coordinating the initialization and fault tolerance of multi-machine, multi-card tasks. The following introduces the standard launcher `torchrun` in the PyTorch community, as well as the enhanced tools and stability mechanisms provided on TorchNPU for large-scale clusters.

| Name | Introduction | Adaptation Notes |
|--|--|--|
|**torchrun**|The native PyTorch launcher. TorchNPU supports the same usage as native PyTorch.|For the specific usage and parameter configuration, see [PyTorch torchrun](https://docs.pytorch.org/docs/2.15/elastic/run.html).|
|**torch_npu_run**|The recommended launcher of TorchNPU. It is an improved version of `torchrun` for large clusters on NPU chips, supporting hierarchical link setup, which greatly improves the startup speed of large-scale clusters. It is recommended for use in large-scale scenarios.|For the specific usage and parameter configuration, see [torch_npu_run](./startup_and_fault_tolerance/torch_npu_run.md).|
|**Watchdog Mechanism**|A collective communication monitoring mechanism provided by TorchNPU. It quickly detects and reports communication errors without affecting training performance, significantly shortening fault detection time.|For the specific usage and parameter configuration, see [Watchdog](../fault_diagnosis/watchdog.md).|
|**Distributed Checkpoint**|Supports saving and restoring models during distributed training. TorchNPU provides capabilities consistent with PyTorch, and the APIs are used in the same way as native ones.|For usage, see [PyTorch Distributed Checkpoint](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html).|

## Communication Strategies

The PyTorch distributed communication layer (C10D) provides collective communication APIs (such as all_reduce and all_gather) and point-to-point communication APIs (such as send and isend). These APIs provide the same semantics through the HCCL backend in the TorchNPU environment.

| Name | Introduction | Adaptation Notes |
|--|--|--|
|**HCCL Communication Backend**|The collective communication library for TorchNPU distributed training. Its interface semantics are consistent with native NCCL, and it supports operations such as AllReduce, Broadcast, AllGather, and ReduceScatter.|For the native communication interfaces, see the [NCCL Communication Description](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html). For specific operations and precautions in the NPU environment, see the [HCCL Collective Communication Library](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_intro.md).|
|**Collective Communication APIs**|Use AllReduce, Broadcast, AllGather, ReduceScatter, and others through the `torch.distributed` interface with the communication backend set to `backend="hccl"`. The usage is consistent with native PyTorch.|For collective communication usage, see the native [PyTorch Collective Communication](https://pytorch.org/docs/stable/distributed.html).|
|**Point-to-Point Communication APIs**|Use send, isend, recv, irecv, and others through the `torch.distributed` interface with the communication backend set to `backend="hccl"`. The usage is consistent with native PyTorch.|For P2P communication usage, see the native [PyTorch P2P Communication](https://pytorch.org/docs/stable/distributed.html#torch.distributed.send).|
|**Ranktable Link Setup**|A cluster link setup mechanism provided by TorchNPU. It specifies a JSON-format rank mapping file through the `RANK_TABLE_FILE` environment variable, presetting the IP and device information of each rank and skipping the default negotiation process to establish links directly.|For the technical details and precautions, see [ranktable Link Setup](./communication_strategy/ranktable_link_setup.md).|
|**Scalable RootInfo Hierarchical Link Setup**|An extension provided by TorchNPU on the default RootInfo negotiation path, enabled by default when the usage conditions are met and can be disabled through `TORCH_HCCL_RANKS_PER_ROOT=-1`. A large-scale communicator can be divided into multiple consecutive and balanced groups, with multiple roots sharing the RootInfo negotiation work, reducing the link setup pressure on a single root.|For the configuration method and usage constraints, see [Scalable RootInfo Hierarchical Link Setup](./communication_strategy/scalable_rootinfo_link_setup.md).|
|**HCCL Symmetric Memory Pool**|Uses the HCCL allocator to manage communication buffers and registers the memory pool with the communicator.|For usage, see [HCCL Symmetric Memory Pool](./communication_strategy/hccl_mem_pool.md).|
|**NPUSHMEM Symmetric Memory**|Provides one-sided put/get (including nbi non-blocking and quiet waiting) whole-block data movement on the process group symmetric memory, and supports mapping the peer memory or signal pad to a `Tensor` through handles for direct read/write (`get_buffer`, `get_signal_pad`), as well as cross-rank signal synchronization on the NPU stream (`put_signal`, `wait_signal`, `barrier`).|For usage, see [NPUSHMEM Symmetric Memory](./communication_strategy/npushmem_ops.md).|

## Infrastructure and Tools

In addition to parallel strategies, distributed training also depends on the support of infrastructure and tools such as data loading and environment initialization. The following tools are used in the same way as native PyTorch on TorchNPU.

| Name | Introduction | Adaptation Notes |
|--|--|--|
|**DistributedSampler**|Ensures that each process loads a different data subset during distributed training. TorchNPU provides usage consistent with PyTorch.|For basic usage, see [PyTorch DistributedSampler](https://pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler).|
|**Distributed Environment Initialization**|TorchNPU provides usage consistent with PyTorch. You only need to change the backend to `hccl` and call `dist.init_process_group(backend="hccl")` for initialization.|For basic usage, see [PyTorch init_process_group](https://pytorch.org/docs/stable/distributed.html#torch.distributed.init_process_group).|

## Parameter Configuration

The communication behavior of an HCCL communicator can be configured through parameters. The following describes how to configure HCCL parameters for different communicators through `pg_options`, enabling differentiated tuning by communicator.

| Name | Introduction | Adaptation Notes |
|--|--|--|
|**Configuring HCCL Communicator Parameters via pg_options**|TorchNPU supports configuring HCCL parameters for different communicators through `pg_options`, such as `hccl_buffer_size` and `group_name`. Compared with the process-level unified settings of environment variables, this feature enables differentiated tuning by communicator, providing more fine-grained control for optimizing communication efficiency and memory usage.|For the supported parameters and usage examples, see [Parameter Configuration](./parameter_configuration/setting_HCCL_communicator_parameter.md).|

## How to Choose a Parallelism Strategy

Refer to the following general guidelines to determine which parallel strategy to use:

- **The model fits on a single card but requires multi-card acceleration**: Use **DDP**. Start multiple processes with `torchrun`. If data loading becomes a bottleneck, use `DistributedSampler` to ensure that data does not overlap across processes, effectively avoiding compute waste and maximizing the parallelism efficiency of data loading and computation.

- **The model cannot fit on a single card**: Use **FSDP**. Shard parameters, gradients, and optimizer states across multiple devices.

- **FSDP reaches its scaling bottleneck**: Add **TP** or **PP** to form multidimensional parallelism (2D/3D parallelism). Use `DeviceMesh` to organize multidimensional communicators and `DTensor` to express tensor sharding relationships.

- **Large-scale multi-node training**: Use **torch_npu_run** instead of `torchrun`.
