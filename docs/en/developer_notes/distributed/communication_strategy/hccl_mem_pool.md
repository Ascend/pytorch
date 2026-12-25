# HCCL Symmetric Memory Pool

## Introduction

This document describes the HCCL symmetric memory pool. TorchNPU supports using the HCCL memory allocator to create `torch.npu.MemPool` and register the memory segments in the pool with the symmetric memory window for collective communication. It applies to users who need to perform collective communication such as AllReduce on HCCL-allocated memory and uniformly manage communication buffers. After registration, newly added and released memory segments are automatically registered and deregistered.

## Application Scenarios

When you need to perform collective communication such as AllReduce on HCCL-allocated memory and uniformly manage the allocation and registration of communication buffers, you can use this feature.

## Usage Guide

Obtain the HCCL backend through the target process group and use the following interfaces to manage the memory pool:

| Interface | Description |
| --- | --- |
| `backend.mem_allocator` | Obtains the HCCL memory allocator, used to create `torch.npu.MemPool`. |
| `backend.register_mem_pool(pool, symm=True)` | Registers the memory segments in the pool with the symmetric memory window. The default value of `symm` is `False`. Currently, only `True` is supported and must be explicitly specified. |
| `backend.deregister_mem_pool(pool)` | Deregisters the memory pool without releasing the Tensors in the pool. |

Use `torch.npu.use_mem_pool(pool)` to route allocations of the current thread in the context to this pool. Existing Tensors are not automatically migrated to the pool. Before registering the symmetric memory pool, initialize the HCCL communicator of the target process group on the device.

The size of the symmetric memory window can be configured through `hccl_sym_win_max_mem_size_per_rank` in `pg_options.hccl_config`. For details, see [Configuring HCCL Communicator Parameters Through pg_options](../parameter_configuration/setting_HCCL_communicator_parameter.md).

> [!NOTE]
>
> **Notes on cross-stream usage of the HCCL symmetric memory pool**:
>
> - Symmetry requirement: Memory allocated from the HCCL symmetric memory pool must remain symmetric across ranks. Do not call `torch.Tensor.record_stream` on tensors allocated from this memory pool. After a tensor is released, the caching allocator must wait until the recorded stream completes the operations on the tensor before reusing the corresponding memory block. Because the completion timing may differ across ranks, the determination results of cache hits and misses may also differ. After the memory pool is registered, if only some ranks apply for new memory segments due to cache misses, only these ranks trigger symmetric memory window registration, which may cause inconsistent registration order across ranks.
> - Recommended practice: Instead of using `record_stream`, keep a reference to the tensor until all streams that use the tensor complete execution. Alternatively, after submitting all related operations and before releasing the tensor, call `torch.npu.Stream.wait_stream` so that the original allocation stream waits for the related operations submitted on other streams to complete.
> - Scope of application: The preceding constraints also apply to operations that record stream usage internally. HCCL point-to-point communication (including asynchronous and batch forms) may record communication streams in send or receive operations. When memory allocation decisions must be completely consistent across ranks, do not pass tensors from this memory pool to the `send`, `recv`, `isend`, `irecv`, or `batch_isend_irecv` interfaces of the HCCL backend.

## Usage Examples

The following example uses single-machine multi-process mode with each process using one NPU to perform AllReduce on the memory pool. Save the code as `hccl_mem_pool_example.py`:

```python
import os

import torch
import torch.distributed as dist
import torch_npu


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    dist.init_process_group(backend="hccl")

    # Warm up to complete communicator initialization on the current device.
    warmup = torch.zeros(1, device=device)
    dist.all_reduce(warmup)
    torch.npu.synchronize(device)
    del warmup

    # Create the memory pool, allocate and register communication buffers.
    backend = dist.group.WORLD._get_backend(device)
    pool = torch.npu.MemPool(backend.mem_allocator)
    with torch.npu.use_mem_pool(pool, device=device):
        tensor = torch.ones(2 * 1024 * 1024, device=device)
    torch.npu.synchronize(device)
    backend.register_mem_pool(pool, symm=True)

    try:
        dist.all_reduce(tensor)
        torch.npu.synchronize(device)
        assert torch.all(tensor == dist.get_world_size()).item()
    finally:
        # Wait for device operations to complete before deregistering, then release the Tensor and memory pool.
        torch.npu.synchronize(device)
        backend.deregister_mem_pool(pool)

    del tensor, pool
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

<!-- npu="A3,950" id2 -->
> [!NOTE]
>
> Run this example in an environment with <term>Atlas A3 training products</term> or <term>Ascend 950PR&950DT products</term> where CANN has been initialized and at least two NPUs are available.
>
> ```bash
> torchrun --standalone --nproc_per_node=2 hccl_mem_pool_example.py
> ```
<!-- end id2 -->

## Constraints

- CANN 9.2.0 or later is required. The hardware and communication operator support scope is subject to the description of the CANN/HCCL version in use.
- All ranks should keep the size and order of corresponding memory allocations consistent, and register and deregister in the same order. The input and output buffers of operations such as AllGather and ReduceScatter should all be allocated in the pool.
- Use the same device, the same HCCL backend, and the same memory pool for registration and deregistration. Wait for communication and device operations to complete before deregistering; then release the Tensors and the memory pool, and finally destroy the process group.
<!-- npu="A3,950" id1 -->
- Only <term>Atlas A3 training products</term> and <term>Ascend 950PR&950DT products</term> support the HCCL symmetric memory pool.
<!-- end id1 -->
