# NPUSHMEM Symmetric Memory

## Introduction

This document describes the symmetric memory feature provided by TorchNPU based on NPUSHMEM. When symmetric memory is used, each rank in a process group allocates a memory block of the same size on its own NPU, and the ranks exchange address mappings through `symm_mem.rendezvous`, so that any rank can directly read from or write to the data buffers and signal pads of other ranks in the group. On this basis, TorchNPU provides two usage modes:

- **One-sided data transfer operators**: You can use `torch.ops.symm_mem.npushmem_*` to have the initiator directly write an entire symmetric tensor to the peer or read it back from the peer, without requiring the peer to invoke a communication operator in coordination. Synchronous transfers and non-blocking transfers (NBI, Non-Blocking Implicit) are supported. Non-blocking transfers can be submitted multiple times in succession, and finally `npushmem_quiet` is called to uniformly wait for their completion.
- **Peer memory views and on-stream signal synchronization**: Through the `SymmetricMemory` handle returned by `symm_mem.rendezvous` (hereinafter referred to as `hdl`), you can call `hdl.get_buffer` to map the symmetric data buffer of any rank in the group to a local `Tensor`, and directly use `copy_`, `fill_`, slicing, or custom operators to read from and write to the peer memory (`hdl.get_signal_pad` maps the signal pad in the same way). In addition, you can call `hdl.put_signal`, `hdl.wait_signal`, and `hdl.barrier` on the current NPU stream to send signals, wait for signals, or perform in-group synchronization, so as to coordinate the read and write order across ranks.

## Application Scenarios

- **One-sided transfer of an entire symmetric tensor**: When you need to copy a symmetric tensor between two ranks in whole blocks without requiring the peer to invoke a communication operator in coordination, you can use the `npushmem_*` read/write operators. In a pipeline scenario where communication overlaps computation, you can first use `npushmem_put_nbi`/`npushmem_get_nbi` to submit multiple non-blocking transfers in succession, then schedule computation that does not depend on the buffer, and finally call `npushmem_quiet` once to wait for all transfers to complete (before submitting a non-blocking operator, the caller's current NPU stream is synchronized first, so the computation that can overlap should be scheduled after the submission).
- **On-demand read/write of peer memory and cross-rank on-stream synchronization**: When you need to read or write only part of the peer buffer (specifying an offset, shape, or data type), or directly read from and write to peer memory in PyTorch operators or custom kernels, you can use `hdl.get_buffer` to obtain a `Tensor` view of the peer memory, and use `hdl.put_signal`, `hdl.wait_signal`, and `hdl.barrier` together on the NPU stream to control the "write before read, read before write" order. If you need to view signal values or implement custom synchronization logic, you can access the signal pad through `hdl.get_signal_pad`.

## Usage Guide

### Initialization and Symmetric Memory Allocation

Before using the feature, complete the following steps in order:

1. Call `torch.distributed.init_process_group` (with the HCCL backend) to initialize the process group.
2. Call `symm_mem.empty` to allocate a symmetric tensor.
3. Call `hdl = symm_mem.rendezvous(tensor, group=dist.group.WORLD)` to exchange the address mappings of each rank in the group and obtain the `SymmetricMemory` handle.

The total size of the symmetric memory heap is 1 GiB by default and can be configured through the environment variable [NPU\_SHMEM\_SYMMETRIC\_SIZE](../../../api/environment_variable/memory_management/NPU_SHMEM_SYMMETRIC_SIZE.md). Each time `symm_mem.empty` is called, in addition to the data buffer, a zeroed signal pad is pre-allocated for `put_signal`, `wait_signal`, and `barrier` to record synchronization states. The byte size of the signal pad can be queried with `symm_mem.get_signal_pad_size()` or modified with `symm_mem.set_signal_pad_size(size)` before calling `symm_mem.empty`. After `rendezvous` completes, it can also be viewed through `hdl.signal_pad_size`.

> [!NOTE]
>
> The symmetric memory heap must cover all symmetric allocations in the process (including the signal pad pre-allocated for each allocation and the alignment overhead). When the capacity is insufficient, `symm_mem.empty` fails and reports an error. The heap size is determined at first use. Modifying the environment variable `NPU_SHMEM_SYMMETRIC_SIZE` during runtime does not take effect.

### One-Sided Data Transfer Operators

After completing process group initialization and symmetric memory allocation, you can use the following operators to transfer data. Except for `torch.ops.symm_mem.npushmem_quiet`, the input parameters of all interfaces have the same meaning: `tensor` is the local symmetric tensor, and `peer` is the rank number of the peer in the process group (valid range `[0, world_size)`; an error is reported when the value is out of range).

| Interface | Description |
| --- | --- |
| `torch.ops.symm_mem.npushmem_put(tensor, peer)` | Synchronous put: writes the local symmetric tensor to the corresponding symmetric tensor on the peer in whole blocks. |
| `torch.ops.symm_mem.npushmem_get(tensor, peer)` | Synchronous get: reads the corresponding symmetric tensor on the peer into the local symmetric tensor in whole blocks. |
| `torch.ops.symm_mem.npushmem_put_nbi(tensor, peer)` | Non-blocking put: synchronizes the caller's current NPU stream before submission (waiting for its queued work to complete), and then submits the transfer. The completion of this transfer is guaranteed by `npushmem_quiet`. |
| `torch.ops.symm_mem.npushmem_get_nbi(tensor, peer)` | Non-blocking get: synchronizes the caller's current NPU stream before submission (waiting for its queued work to complete), and then submits the transfer. The completion of this transfer is guaranteed by `npushmem_quiet`. |
| `torch.ops.symm_mem.npushmem_quiet(tensor)` | Waits for all previous NBI submissions on the local side to complete. The input tensor is used only to determine the device. |
| `torch.ops.symm_mem.nvshmem_put(tensor, peer)` | Deprecated alias: emits a warning once and then forwards to `npushmem_put`. |
| `torch.ops.symm_mem.nvshmem_get(tensor, peer)` | Deprecated alias: emits a warning once and then forwards to `npushmem_get`. |

> [!NOTE]
>
> - The `npushmem_*` data transfer operators support only whole-block transfers of contiguous tensors, and the input must be a contiguous tensor allocated with `symm_mem.empty` and mapped through `rendezvous`. The operators transfer data in whole blocks by bytes and have no restriction on the data type. Offsets, slicing, and non-contiguous views are not supported. To transfer non-contiguous data, handle each direction separately: in the put direction (`npushmem_put`/`npushmem_put_nbi`), first create a symmetric tensor of the same shape with `symm_mem.empty`, copy the data into the tensor with `copy_`, and then call the transfer operator. In the get direction (`npushmem_get`/`npushmem_get_nbi`), first call the transfer operator to pull the data into a temporary symmetric tensor, and after the synchronous operator returns (for NBI, after `npushmem_quiet` returns), copy the data back to the user's non-contiguous target tensor with `copy_`.
> - From the successful submission of `npushmem_put_nbi`/`npushmem_get_nbi` by the calling process until `npushmem_quiet` returns, the corresponding buffer is in the in-transit state of the transfer and must not be reused: the local source buffer of put must not be modified (the transfer engine may still be reading it), and the local destination buffer of get must not be read (the data may not be fully written yet, and reading it will return stale values).
> - The RMA engine does not maintain cache flushing or invalidation on either end. When using the `npushmem_*` transfer operators, the receiving end must not write to the buffer locally and then read it before consuming the data written by the remote end: residual valid cache lines may mask the data written by the remote end, causing the local stale values to be read. For a buffer that has never been written to by the local side, the read result is exactly the data written by the remote end.

### Buffer View and Signal Synchronization Interfaces

After obtaining the handle with `hdl = symm_mem.rendezvous(tensor, group=dist.group.WORLD)`, you can use the following interfaces to obtain peer memory views and perform cross-rank synchronization on the NPU stream. Here, `rank`, `dst_rank`, and `src_rank` are all rank numbers in the communication group to which the handle belongs (valid range `[0, hdl.world_size)`; an error is reported when the value is out of range):

| Interface | Description |
| --- | --- |
| `hdl.get_buffer(rank, sizes, dtype, storage_offset=0)` | Returns a `Tensor` view pointing to the symmetric data buffer of the specified `rank` in the group. Reads and writes to this `Tensor` directly access the symmetric memory of `rank`. `sizes` is the shape of the view, `dtype` is the data type, and `storage_offset` is the starting offset counted in the number of `dtype` elements (default `0`). |
| `hdl.get_signal_pad(rank, sizes=[], dtype=None, storage_offset=0)` | Returns a `Tensor` view pointing to the signal pad of the specified `rank` in the group. `dtype` defaults to `torch.uint32`. When `sizes` is empty, a one-dimensional view covering the entire signal pad is returned, and `storage_offset` is counted in the number of elements. |
| `hdl.put_signal(dst_rank, channel=0, timeout_ms=0)` | Sends a signal to `dst_rank` on the current NPU stream: after waiting for the preceding writes on the same stream to complete, atomically sets the corresponding slot in the signal pad of `dst_rank` from `0` to `1`. If the slot is still `1` (the previous signal has not yet been processed by `dst_rank` through waiting), the slot is polled on the device side until it becomes `0`. |
| `hdl.wait_signal(src_rank, channel=0, timeout_ms=0)` | Waits for a signal from `src_rank` on the current NPU stream: polls the corresponding slot in the local signal pad on the device side, and after it becomes `1`, atomically clears it to `0`, and then allows the subsequent operators on the same stream to execute, ensuring that subsequent reads can see the data written by `src_rank` before sending the signal. |
| `hdl.barrier(channel=0, timeout_ms=0)` | Synchronizes all ranks in the communication group on the current NPU stream: each rank sends signals to every other rank on the specified `channel`, and continues to execute subsequent tasks on the same stream only after all peer signals arrive (a single-rank group completes directly). |

The parameters and execution modes of the synchronization interfaces are described as follows:

- **`channel` (signal channel)**: The default value is `0`, and the valid range is `[0, hdl.signal_pad_size // (4 * hdl.world_size))`. An error is reported when the value is out of range. Each channel occupies `hdl.world_size` `uint32` slots in the signal pad of each rank: `put_signal(dst_rank, channel)` writes to the `channel * hdl.world_size + hdl.rank`-th slot in the signal pad of `dst_rank`, and `wait_signal(src_rank, channel)` waits for and clears the `channel * hdl.world_size + src_rank`-th slot in the local signal pad. Different channels do not interfere with each other and can be used to distinguish different synchronization phases (for example, use `channel=1` to notify that "data has been written" and `channel=2` to confirm that "data has been read").
- **`timeout_ms` (device-side timeout)**: The unit is milliseconds, and the default value is `0` (timeout checking is disabled). When set to a positive integer, if the time the device side waits for a signal exceeds `timeout_ms` (in `barrier`, the sending phase and the waiting phase for each peer rank are timed separately), the kernel prints a timeout log and triggers a device-side trap to terminate the current stream task, preventing infinite hanging in the event of a deadlock.
- **Asynchronous submission and stream-ordered execution**: `put_signal`, `wait_signal`, and `barrier` only submit synchronization kernels to the current NPU stream on the CPU side and return `None` immediately, without blocking the host thread. The actual signal updates and waits are executed on the current NPU stream in the order of submission.

> [!NOTE]
>
> - In `get_buffer` and `get_signal_pad`, `storage_offset` is calculated based on the number of elements of the target `dtype` (rather than the number of bytes). The total number of bytes occupied by the offset and the view elements must not exceed the data buffer size or `hdl.signal_pad_size`. The original symmetric tensor or `hdl` must be kept alive while the view is in use. When the original symmetric tensor, `hdl`, and all view references are deleted, TorchNPU first waits for the submitted stream tasks on the NPU to complete, and then releases the underlying symmetric memory. Therefore, after calling the asynchronous `hdl.barrier()`, you can directly execute `del` to release the related objects without additional manual device synchronization. Call `destroy_process_group` only after all ranks release the objects related to symmetric memory.
> - The same `channel` shares the same group of slots in the signal pad: all ranks in the communication group must call `barrier` the same number of times and in the same order, and must not mix unpaired `put_signal`/`wait_signal` with `barrier` on the same `channel`. If you manually modify signal pad data through `get_signal_pad`, use a separate channel area to avoid overwriting the channel slots in use by `put_signal`, `wait_signal`, or `barrier`.
> - `wait_signal` clearing the signal slot from `1` to `0` only means that the receiving end has received the signal. At this time, subsequent read operators may still be executing on the stream and have not finished reading the buffer data. Once the slot is cleared, the sender's next `put_signal` on the same `channel` can continue to write a signal. Therefore, when reusing the same buffer in a loop, the receiving end needs to send a signal back to the sending end through another `channel` (or call `barrier`) after reading the data, and the sending end overwrites the buffer with the next round of data only after receiving the confirmation. If symmetric memory and signal interfaces are used alternately on different NPU streams, use `torch.npu.Event` or stream synchronization to guarantee the order.

## Usage Examples

### Example 1: Non-Blocking One-Sided Transfer (npushmem\_put\_nbi / npushmem\_quiet)

The following example uses single-machine multi-process mode, with each process using one NPU. Rank 0 writes data to rank 1 in a one-sided manner. The buffer on the receiving end (rank 1) has never been written to in this process, so the read result is exactly the data written by rank 0. Save the code as `npushmem_ops_example.py`:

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
        # After quiet returns, all previously submitted nbi transfers have been completed.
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
> This example must be run in an environment where CANN has been initialized and at least two NPUs are available:
>
> ```bash
> torchrun --standalone --nproc_per_node=2 npushmem_ops_example.py
> ```

### Example 2: Mapping Peer Buffers and Cross-Rank On-Stream Synchronization (get\_buffer / put\_signal / wait\_signal / barrier)

The following example demonstrates a multi-round producer-consumer synchronization mechanism on an independent NPU stream with two cards: rank 1 obtains a Tensor view of the rank 0 symmetric buffer through `hdl.get_buffer` and directly writes new data to the memory of rank 0 in each iteration. Then, rank 1 calls `put_signal` on `channel=1` to notify rank 0 to read the data, and calls `wait_signal` on `channel=2` to wait for the read confirmation from rank 0. After the confirmation, it enters the next round of overwriting. Before and after the loop, `hdl.barrier` aligns the execution progress of the two ranks. Save the code as `npushmem_signal_sync_example.py`:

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

    # Obtain the local signal pad view to verify the default type and capacity.
    signal_pad = hdl.get_signal_pad(hdl.rank)
    assert signal_pad.dtype == torch.uint32
    assert signal_pad.numel() == hdl.signal_pad_size // 4

    torch.npu.synchronize(device)
    work_stream = torch.npu.Stream()
    with torch.npu.stream(work_stream):
        # Wait for rank 0 to finish its initial writes before starting cross-rank writes.
        hdl.barrier(channel=0, timeout_ms=15000)
        rank0_buf = hdl.get_buffer(0, (numel,), torch.float32)

        for step in range(1, 5):
            value = float(step * 10)
            if hdl.rank == 1:
                rank0_buf.fill_(value)
                hdl.put_signal(dst_rank=0, channel=1, timeout_ms=15000)
                # Wait for rank 0 to finish reading the current round of data before overwriting it with the next round.
                hdl.wait_signal(src_rank=0, channel=2, timeout_ms=15000)
            elif hdl.rank == 0:
                hdl.wait_signal(src_rank=1, channel=1, timeout_ms=15000)
                expected = torch.full((numel,), value, dtype=torch.float32, device=device)
                assert torch.equal(rank0_buf, expected)
                hdl.put_signal(dst_rank=1, channel=2, timeout_ms=15000)

        hdl.barrier(channel=0, timeout_ms=15000)

    # Delete the view, handle, and symmetric tensor first. When the last reference is released, the device stream tasks are automatically waited for.
    del rank0_buf, signal_pad, hdl, tensor
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

> [!NOTE]
>
> This example must be run in an environment where CANN has been initialized and at least two NPUs are available:
>
> ```bash
> torchrun --standalone --nproc_per_node=2 npushmem_signal_sync_example.py
> ```

## Constraints

- `npushmem_put_nbi`/`npushmem_get_nbi` require CANN/shmem (libshmem) release/v1.7.0 or later. `npushmem_put`/`npushmem_get` and `npushmem_quiet` have no additional requirements on the libshmem version. For details, refer to the supporting documentation of the CANN version in use.
- `put_signal`, `wait_signal`, and `barrier` support CANN 9.2.0 and later. When building from source, you need to set the target architecture environment variable `NPU_SYMM_MEM_ARCH` (for example, `dav-3510`) and use the corresponding BiSheng compiler that can compile signal kernels for this architecture. If the installation package does not include signal kernels, you are prompted to recompile when calling these three interfaces. See [Building the symmetric memory signal kernels](../../../installation_guide/references/building_from_source.md#compiling-the-symmetric-memory-signal-kernel-optional) for instructions.
<!-- npu="950" id1 -->
- Only <term>Ascend 950PR&950DT products</term> support NPUSHMEM symmetric memory.
<!-- end id1 -->
