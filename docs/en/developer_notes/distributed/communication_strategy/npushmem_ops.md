# NPUSHMEM Symmetric Memory

## Introduction

This document describes the symmetric memory feature provided by TorchNPU based on NPUSHMEM. When using symmetric memory, all ranks in a process group allocate memory blocks of the same size on their own NPUs and exchange address mappings through `symm_mem.rendezvous`, so that any rank can directly read and write the data buffers and signal pads of the other ranks in the group. On this basis, TorchNPU provides two usage modes:

- **One-sided data movement operators**: The initiator directly writes the entire symmetric tensor to or reads it back from the peer through `torch.ops.symm_mem.npushmem_*`, without requiring the peer to call a communication operator. Both synchronous movement and non-blocking movement (NBI, Non-Blocking Implicit) are supported. Non-blocking movement can be submitted multiple times consecutively, and finally `npushmem_quiet` is called once to wait for all movements to complete.
- **Peer memory views and on-stream signal synchronization**: Through the `SymmetricMemory` handle returned by `symm_mem.rendezvous` (denoted as `hdl` hereinafter), you can call `hdl.get_buffer` to map the symmetric data buffer of any rank in the group to a local `Tensor` and directly read and write peer memory with `copy_`, `fill_`, slicing, or custom operators (`hdl.get_signal_pad` maps the signal pad in the same way). Meanwhile, you can call `hdl.put_signal`, `hdl.wait_signal`, and `hdl.barrier` on the current NPU stream to send signals, wait for signals, or perform in-group synchronization, coordinating the read and write order across ranks.

## Application Scenarios

- **Whole-block movement of a symmetric tensor**: When you need to copy an entire symmetric tensor between two ranks and do not need the peer to call a communication operator, you can use the `npushmem_*` read and write operators. In pipeline scenarios where communication overlaps computation, you can first submit multiple non-blocking movements consecutively with `npushmem_put_nbi`/`npushmem_get_nbi`, then arrange computation that does not depend on the buffer, and finally call `npushmem_quiet` once to wait for all movements to complete (non-blocking operators first synchronize the caller's current NPU stream before submission, so overlapping computation should be placed after submission).
- **On-demand peer memory read/write and cross-rank on-stream synchronization**: When you need to read or write only part of a peer buffer (specifying the offset, shape, or data type), or directly read and write peer memory in PyTorch operators or custom kernels, you can use `hdl.get_buffer` to obtain a `Tensor` view of the peer memory, and use `hdl.put_signal`, `hdl.wait_signal`, and `hdl.barrier` to control the order of "write then read, read then write" on the NPU stream; if you need to view signal values or implement custom synchronization logic, you can access the signal pad through `hdl.get_signal_pad`.

## Usage Guide

### Initialization and Symmetric Memory Allocation

Before use, complete the following steps in order:

1. Call `torch.distributed.init_process_group` (HCCL backend) to initialize the process group.
2. Call `symm_mem.empty` to allocate a symmetric tensor.
3. Call `hdl = symm_mem.rendezvous(tensor, group=dist.group.WORLD)` to exchange the address mappings of all ranks in the group and obtain the `SymmetricMemory` handle.

The total size of the symmetric memory heap is 1 GiB by default and can be configured through the environment variable [NPU\_SHMEM\_SYMMETRIC\_SIZE](../../../api/environment_variable/memory_management/NPU_SHMEM_SYMMETRIC_SIZE.md). In each `symm_mem.empty` allocation, in addition to the data buffer, a zeroed signal pad is allocated in advance for `put_signal`, `wait_signal`, and `barrier` to record synchronization states. Before calling `symm_mem.empty`, you can query the byte size of the signal pad through `symm_mem.get_signal_pad_size()` or modify it through `symm_mem.set_signal_pad_size(size)`; after `rendezvous` is complete, you can also view it through `hdl.signal_pad_size`.

> [!NOTE]
>
> The symmetric memory heap must cover all symmetric allocations in the process (including the signal pad prepended to each allocation and the alignment overhead). If the capacity is insufficient, `symm_mem.empty` fails and reports an error. The heap size is determined at first use; modifying the environment variable `NPU_SHMEM_SYMMETRIC_SIZE` while running does not take effect.

### One-Sided Data Movement Operators

After completing process group initialization and symmetric memory allocation, you can use the following operators to move data. Except for `torch.ops.symm_mem.npushmem_quiet`, all interfaces have the same input parameter meanings: `tensor` is the local symmetric tensor, and `peer` is the rank number of the peer in the process group (value range `[0, world_size)`; an error is reported if out of range).

| Interface | Description |
| --- | --- |
| `torch.ops.symm_mem.npushmem_put(tensor, peer)` | Synchronous put: writes the entire local symmetric tensor to the symmetric tensor corresponding to the peer. |
| `torch.ops.symm_mem.npushmem_get(tensor, peer)` | Synchronous get: reads the entire symmetric tensor corresponding to the peer into the local symmetric tensor. |
| `torch.ops.symm_mem.npushmem_put_nbi(tensor, peer)` | Non-blocking put: synchronizes the caller's current NPU stream before submission (waits for its queued work to complete), and then submits the movement; the completion of this movement is guaranteed by `npushmem_quiet`. |
| `torch.ops.symm_mem.npushmem_get_nbi(tensor, peer)` | Non-blocking get: synchronizes the caller's current NPU stream before submission (waits for its queued work to complete), and then submits the movement; the completion of this movement is guaranteed by `npushmem_quiet`. |
| `torch.ops.symm_mem.npushmem_quiet(tensor)` | Waits for all previously submitted NBI movements on the local side to complete; the input tensor is only used to determine the device. |
| `torch.ops.symm_mem.nvshmem_put(tensor, peer)` | Deprecated alias: forwards to `npushmem_put` after one warning. |
| `torch.ops.symm_mem.nvshmem_get(tensor, peer)` | Deprecated alias: forwards to `npushmem_get` after one warning. |

> [!NOTE]
>
> - The `npushmem_*` data movement operators only support whole-block movement of contiguous tensors, and the input must be a contiguous tensor allocated through `symm_mem.empty` and mapped through `rendezvous`. The operators move data in whole blocks by bytes, without restrictions on data types, and do not support offsets, slicing, or non-contiguous views. To move non-contiguous data, handle it by direction: for the put direction (`npushmem_put`/`npushmem_put_nbi`), first create a symmetric tensor of the same shape with `symm_mem.empty`, copy the data into the tensor with `copy_`, and then call the movement operator; for the get direction (`npushmem_get`/`npushmem_get_nbi`), first call the movement operator to pull the data into a temporary symmetric tensor, and after the synchronous operator returns (for nbi, after `npushmem_quiet` returns) copy it back to the user's non-contiguous target tensor with `copy_`.
> - From the time the caller process successfully submits `npushmem_put_nbi`/`npushmem_get_nbi` until `npushmem_quiet` returns, the corresponding buffers are in transit and must not be reused: the local source buffer of put must not be modified (the transfer engine may still be reading it), and the local destination buffer of get must not be read (the data may not be fully written, and reading it will obtain stale values).
> - The RMA engine does not maintain cache flush and invalidation on the two ends. When using the `npushmem_*` movement operators, before the receiver consumes the data written by the remote end, do not write to the buffer locally and then read it: residual valid cache lines may mask the data written by the remote end, causing the local side to read stale values. For a buffer that has never been written locally, the read result is exactly the data written by the remote end.

### Buffer View and Signal Synchronization Interfaces

After obtaining the handle through `hdl = symm_mem.rendezvous(tensor, group=dist.group.WORLD)`, you can use the following interfaces to query the process group name, obtain peer memory views, and perform cross-rank synchronization on the NPU stream. `rank`, `dst_rank`, and `src_rank` are all rank numbers in the communication group to which the handle belongs (value range `[0, hdl.world_size)`; an error is reported if out of range):

| Interface | Description |
| --- | --- |
| `hdl.group_name` | Read-only string attribute that returns the process group name used when calling `symm_mem.rendezvous` to establish the mapping. When the same tensor is mapped in different process groups, each handle returns the corresponding group name. This attribute is supported only in PyTorch 2.16.0 and later versions. |
| `hdl.get_buffer(rank, sizes, dtype, storage_offset=0)` | Returns a `Tensor` view pointing to the symmetric data buffer of the specified `rank` in the group. Reading and writing this `Tensor` directly accesses the symmetric memory of `rank`. `sizes` is the view shape, `dtype` is the data type, and `storage_offset` is the starting offset counted in the number of `dtype` elements (defaults to `0`). |
| `hdl.get_signal_pad(rank, sizes=[], dtype=None, storage_offset=0)` | Returns a `Tensor` view pointing to the signal pad of the specified `rank` in the group. `dtype` defaults to `torch.uint32`; when `sizes` is empty, a one-dimensional view covering the entire signal pad is returned, and `storage_offset` is counted in the number of elements. |
| `hdl.put_signal(dst_rank, channel=0, timeout_ms=0)` | Sends a signal to `dst_rank` on the current NPU stream: after waiting for the preceding writes on the same stream to complete, atomically sets the corresponding slot in the `dst_rank` signal pad from `0` to `1`; if the slot is still `1` (the previous signal has not been waited on and processed by `dst_rank`), polls and waits on the device side until the slot becomes `0`. |
| `hdl.wait_signal(src_rank, channel=0, timeout_ms=0)` | Waits for a signal from `src_rank` on the current NPU stream: polls the corresponding slot in the local signal pad on the device side, and after the slot becomes `1`, atomically clears it to `0`, then allows subsequent operators on the same stream to execute, ensuring that subsequent reads can see the data written before `src_rank` sent the signal. |
| `hdl.barrier(channel=0, timeout_ms=0)` | Synchronizes all ranks in the communication group on the current NPU stream: each rank sends signals to every other rank on the specified `channel` and waits for all peer signals to arrive before continuing with subsequent tasks on the same stream (a single-rank group completes directly). |

The parameters and execution modes of the synchronization interfaces are described as follows:

- **`channel` (signal channel)**: The default value is `0`, and the value range is `[0, hdl.signal_pad_size // (4 * hdl.world_size))`; an error is reported if out of range. Each channel occupies `hdl.world_size` `uint32` slots in the signal pad of each rank: `put_signal(dst_rank, channel)` writes to slot `channel * hdl.world_size + hdl.rank` of the `dst_rank` signal pad, and `wait_signal(src_rank, channel)` waits for and clears slot `channel * hdl.world_size + src_rank` of the local signal pad. Different channels do not interfere with each other and can be used to distinguish different synchronization stages (for example, use `channel=1` to notify "data has been written" and `channel=2` to confirm "data has been fully read").
- **`timeout_ms` (device-side timeout)**: The unit is milliseconds and the default value is `0` (timeout check is disabled). When set to a positive integer, if the device-side time spent waiting for signals exceeds `timeout_ms` (in `barrier`, the sending phase and the waiting phase are timed separately for each peer rank), the kernel prints a timeout log and triggers a device-side trap, terminating the current stream task to avoid infinite hanging when a deadlock occurs.
- **Asynchronous submission and in-stream execution**: On the CPU side, `put_signal`, `wait_signal`, and `barrier` only submit synchronization kernels to the current NPU stream and immediately return `None`, without blocking the host thread; the actual signal updates and waits are executed on the current NPU stream in submission order.

> [!NOTE]
>
> - The `storage_offset` in `get_buffer` and `get_signal_pad` is counted in the number of elements of the target `dtype` (rather than the number of bytes). The total bytes occupied by the offset and the view elements must not exceed the data buffer size or `hdl.signal_pad_size`. Keep the original symmetric tensor or `hdl` alive while using the view. When the original symmetric tensor, `hdl`, and all view references are deleted, TorchNPU first waits for the submitted stream tasks on the NPU to complete, and then releases the underlying symmetric memory. Therefore, after calling the asynchronous `hdl.barrier()`, you can directly execute `del` to release related objects without additional manual device synchronization. Call `destroy_process_group` only after all ranks have released the objects related to symmetric memory.
> - The same `channel` shares the same set of slots in the signal pad: all ranks in the communication group must call `barrier` the same number of times and in the same order, and do not mix unpaired `put_signal`/`wait_signal` with `barrier` on the same `channel`; if you manually modify signal pad data through `get_signal_pad`, use a separate channel area to avoid overwriting the channel slots in use by `put_signal`, `wait_signal`, or `barrier`.
> - `wait_signal` clearing the signal slot from `1` to `0` only means that the receiver has received the signal. At this time, subsequent read operators may still be executing on the stream and may not have finished reading the buffer data. Once the slot is cleared, the sender can continue to write signals in the next `put_signal` on the same `channel`. Therefore, when reusing the same buffer in a loop, the receiver needs to send a signal back to the sender through another `channel` (or call `barrier`) after finishing reading the data, and the sender overwrites and writes the next round of data only after receiving the acknowledgment. If you alternate between symmetric memory and signal interfaces across different NPU streams, ensure the order through `torch.npu.Event` or stream synchronization.

## Usage Examples

### Example 1: Non-blocking One-Sided Movement (npushmem\_put\_nbi / npushmem\_quiet)

The following example uses single-machine multi-process mode with each process using one NPU, where rank 0 writes data to rank 1 in a one-sided manner. The buffer of the receiver (rank 1) has never been written in this process, so the read result is exactly the data written by rank 0. Save the code as `npushmem_ops_example.py`:

```python
import os

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import torch_npu


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    dist.init_process_group(backend="hccl")

    numel = 16 * 1024 * 1024
    tensor = symm_mem.empty(numel, dtype=torch.float, device=device)
    symm_mem.rendezvous(tensor, group=dist.group.WORLD)

    if dist.get_rank() == 0:
        tensor.fill_(3.0)
        torch.ops.symm_mem.npushmem_put_nbi(tensor, 1)
        # After quiet returns, all previously submitted nbi movements are complete.
        torch.ops.symm_mem.npushmem_quiet(tensor)
    dist.barrier()
    if dist.get_rank() == 1:
        # This process has not written to the buffer, so the read result is the data written by the peer.
        expected = torch.full((numel,), 3.0, device=device)
        assert torch.equal(tensor, expected)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

> [!NOTE]
>
> Run this example in an environment where the CANN environment has been initialized and at least two NPUs are available:
>
> ```bash
> torchrun --standalone --nproc_per_node=2 npushmem_ops_example.py
> ```

### Example 2: Mapping Peer Buffers and Cross-Rank On-Stream Synchronization (get\_buffer / put\_signal / wait\_signal / barrier)

The following example demonstrates a multi-round producer-consumer synchronization mechanism between two cards on an independent NPU stream: rank 1 obtains a Tensor view of the rank 0 symmetric buffer through `hdl.get_buffer` and directly writes new data to the rank 0 memory in each iteration. Then, rank 1 calls `put_signal` on `channel=1` to notify rank 0 to read the data, and calls `wait_signal` on `channel=2` to wait for the read acknowledgment from rank 0, and enters the next round of overwrite writes after the acknowledgment is complete. Before and after the loop, `hdl.barrier` is used to align the execution progress of the two ranks. Save the code as `npushmem_signal_sync_example.py`:

```python
import os

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import torch_npu


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    dist.init_process_group(backend="hccl")

    numel = 64
    tensor = symm_mem.empty(numel, dtype=torch.float32, device=device)
    tensor.fill_(-1.0)
    hdl = symm_mem.rendezvous(tensor, group=dist.group.WORLD)

    # Obtain the local signal pad view and verify the default type and capacity.
    signal_pad = hdl.get_signal_pad(hdl.rank)
    assert signal_pad.dtype == torch.uint32
    assert signal_pad.numel() == hdl.signal_pad_size // 4

    torch.npu.synchronize(device)
    work_stream = torch.npu.Stream()
    with torch.npu.stream(work_stream):
        # Wait for the initial write of rank 0 to complete before starting cross-rank writes.
        hdl.barrier(channel=0, timeout_ms=15000)
        rank0_buf = hdl.get_buffer(0, (numel,), torch.float32)

        for step in range(1, 5):
            value = float(step * 10)
            if hdl.rank == 1:
                rank0_buf.fill_(value)
                hdl.put_signal(dst_rank=0, channel=1, timeout_ms=15000)
                # Wait for rank 0 to finish reading the current round of data before overwriting the next round.
                hdl.wait_signal(src_rank=0, channel=2, timeout_ms=15000)
            elif hdl.rank == 0:
                hdl.wait_signal(src_rank=1, channel=1, timeout_ms=15000)
                expected = torch.full((numel,), value, dtype=torch.float32, device=device)
                assert torch.equal(rank0_buf, expected)
                hdl.put_signal(dst_rank=1, channel=2, timeout_ms=15000)

        hdl.barrier(channel=0, timeout_ms=15000)

    # Delete the view, handle, and symmetric tensor first; when the last reference is released, device stream tasks are automatically waited for.
    del rank0_buf, signal_pad, hdl, tensor
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

> [!NOTE]
>
> Run this example in an environment where the CANN environment has been initialized and at least two NPUs are available:
>
> ```bash
> torchrun --standalone --nproc_per_node=2 npushmem_signal_sync_example.py
> ```

## Constraints

- `npushmem_put_nbi`/`npushmem_get_nbi` depend on CANN/shmem (libshmem) release/v1.7.0 or later; `npushmem_put`/`npushmem_get` and `npushmem_quiet` have no additional requirements on the libshmem version. For details, refer to the documentation that accompanies the CANN version in use.
- `put_signal`, `wait_signal`, and `barrier` support CANN 9.2.0 or later. During source code building, you need to configure the target architecture environment variable `NPU_SYMM_MEM_ARCH` (for example, `dav-3510`) and use the matching `bisheng` compiler that can compile signal kernels for this architecture. If the installation package does not contain signal kernels, you will be prompted to recompile when calling these three interfaces. For specific configuration, see [Building from Source](../../../installation_guide/building_from_source.md#symm_mem_build).
<!-- npu="950" id1 -->
- Only <term>Ascend 950PR&950DT products</term> support NPUSHMEM symmetric memory.
<!-- end id1 -->
