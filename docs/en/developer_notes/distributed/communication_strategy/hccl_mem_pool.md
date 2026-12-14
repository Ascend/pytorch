# HCCL Symmetric Memory Pool

## Introduction

This document describes the HCCL symmetric memory pool. TorchNPU supports using the HCCL memory allocator to create a `torch.npu.MemPool` and register the memory segments in the pool to a symmetric memory window for collective communication. It is suitable for users who need to perform collective communications such as AllReduce on memory allocated by HCCL and uniformly manage communication buffers. After registration, newly added and released memory segments are automatically registered and deregistered.

## Application Scenarios

You can use this feature when you need to perform collective communications such as AllReduce on memory allocated by HCCL and uniformly manage the allocation and registration of communication buffers.

## Usage Guide

Obtain the HCCL backend through the target process group and use the following interfaces to manage the memory pool:

| Interface | Description |
| --- | --- |
| `backend.mem_allocator` | Obtains the HCCL memory allocator, used to create a `torch.npu.MemPool`. |
| `backend.register_mem_pool(pool, symm=True)` | Registers the memory segments in the pool to the symmetric memory window. `symm` defaults to `False`, and currently only `True` is supported, which must be explicitly specified. |
| `backend.deregister_mem_pool(pool)` | Deregisters the memory pool without releasing the Tensors in the pool. |

Use `torch.npu.use_mem_pool(pool)` to route the allocations of the current thread in the context to the pool. Existing Tensors are not automatically migrated into the pool. Before registering a symmetric memory pool, initialize the HCCL communicator of the target process group on the device.

The symmetric memory window size can be configured through `hccl_sym_win_max_mem_size_per_rank` in `pg_options.hccl_config`. For details, see [Configuring HCCL Communicator Parameters Through pg_options](../parameter_configuration/setting_HCCL_communicator_parameter.md).

## Usage Examples

The following example uses single-machine multi-process mode, with each process using one NPU, and performs AllReduce on the memory pool. Save the code as `hccl_mem_pool_example.py`:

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

    # Warm up to complete the communicator initialization on the current device.
    warmup = torch.zeros(1, device=device)
    dist.all_reduce(warmup)
    torch.npu.synchronize(device)
    del warmup

    # Create the memory pool, and allocate and register communication buffers.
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
        # Wait for the device operations to complete before deregistering, and then release the Tensor and memory pool.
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
> This example must be run in an environment where CANN has been initialized and at least two NPUs are available on <term>Atlas A3 products</term> or <term>Ascend 950PR & 950DT products</term>.
>
> ```bash
> torchrun --standalone --nproc_per_node=2 hccl_mem_pool_example.py
> ```
<!-- end id2 -->

## Constraints

- CANN 9.2.0 or later is required. The supported hardware and communication operators are subject to the description of the CANN/HCCL version in use.
- The NPU caching allocator must be enabled and `expandable_segments` must be disabled. For details, see [PYTORCH_NPU_ALLOC_CONF](../../../api/environment_variable/memory_management/PYTORCH_NPU_ALLOC_CONF.md).
- Each rank should keep the size and order of the corresponding memory allocations consistent, and register and deregister them in a consistent order. The input and output buffers of operations such as AllGather and ReduceScatter should all be allocated in the pool.
- Registration and deregistration should use the same device, the same HCCL backend, and the same memory pool. Before deregistration, wait for the communication and device operations to complete. Then release the Tensor and memory pool, and finally destroy the process group.
<!-- npu="A3,950" id1 -->
- Only <term>Atlas A3 products</term> and <term>Ascend 950PR & 950DT products</term> support the HCCL symmetric memory pool.
<!-- end id1 -->
