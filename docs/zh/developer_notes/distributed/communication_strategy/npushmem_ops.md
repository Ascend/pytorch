# NPUSHMEM对称内存

## 简介

本文档介绍TorchNPU基于NPUSHMEM提供的对称内存（symmetric memory）功能。使用对称内存时，进程组内各rank在各自NPU上分配大小相同的内存块，并通过`symm_mem.rendezvous`交换地址映射，使任一rank可以直接读写组内其他rank的数据缓冲区和信号区（signal pad）。在此基础上，TorchNPU提供两类使用方式：

- **单边数据搬运算子**：通过`torch.ops.symm_mem.npushmem_*`由发起端直接将整个对称张量写入对端或从对端读回，无需对端调用通信算子配合。支持同步搬运和非阻塞搬运（NBI，Non-Blocking Implicit，隐式非阻塞），非阻塞搬运可连续提交多次，最后通过`npushmem_quiet`统一等待完成。
- **对端内存视图与流上信号同步**：通过`symm_mem.rendezvous`返回的`SymmetricMemory`句柄（下文记为`hdl`），调用`hdl.get_buffer`可将组内任意rank的对称数据缓冲区映射为本端`Tensor`，直接用`copy_`、`fill_`、切片或自定义算子读写对端内存（`hdl.get_signal_pad`同理映射信号区）；同时可在当前NPU流上调用`hdl.put_signal`、`hdl.wait_signal`和`hdl.barrier`发送信号、等待信号或执行组内同步，协调跨rank的读写顺序。

## 使用场景

- **整块对称张量的单边搬运**：需要在两个rank之间整块拷贝对称张量、且无需对端调用通信算子配合时，可使用`npushmem_*`读写算子。在通信与计算重叠的流水场景下，可先用`npushmem_put_nbi`/`npushmem_get_nbi`连续提交多次非阻塞搬运，再安排不依赖该缓冲区的计算，最后调用一次`npushmem_quiet`等待搬运全部完成（非阻塞算子提交前会先同步调用方当前NPU stream，因此可重叠的计算应放在提交之后）。
- **按需读写对端内存与跨rank流上同步**：需要只读写对端缓冲区的部分区域（指定偏移、形状或数据类型），或直接在PyTorch算子、自定义内核中读写对端内存时，可使用`hdl.get_buffer`获取对端内存的`Tensor`视图，并配合`hdl.put_signal`、`hdl.wait_signal`和`hdl.barrier`在NPU流上控制“写完再读、读完再写”的顺序；如需查看信号值或实现自定义同步逻辑，可通过`hdl.get_signal_pad`访问信号区。

## 使用指导

### 初始化与对称内存分配

使用前请按顺序完成以下步骤：

1. 调用`torch.distributed.init_process_group`（HCCL后端）初始化进程组。
2. 调用`symm_mem.empty`分配对称张量。
3. 调用`hdl = symm_mem.rendezvous(tensor, group=dist.group.WORLD)`交换组内各rank的地址映射并获取`SymmetricMemory`句柄。

对称内存堆总大小默认为1 GiB，可通过环境变量[NPU\_SHMEM\_SYMMETRIC\_SIZE](../../../api/environment_variable/memory_management/NPU_SHMEM_SYMMETRIC_SIZE.md)配置。每次`symm_mem.empty`分配时，除数据缓冲区外还会前置分配一块清零的信号区，供`put_signal`、`wait_signal`和`barrier`记录同步状态。信号区的字节大小可在调用`symm_mem.empty`前通过`symm_mem.get_signal_pad_size()`查询或`symm_mem.set_signal_pad_size(size)`修改，完成`rendezvous`后也可通过`hdl.signal_pad_size`查看。

> [!NOTE]
>
> 对称内存堆需覆盖进程内的全部对称分配（含每次分配前置的信号区与对齐开销），容量不足时`symm_mem.empty`分配失败并报错；堆大小在首次使用时确定，运行中修改环境变量`NPU_SHMEM_SYMMETRIC_SIZE`不生效。

### 单边数据搬运算子

完成进程组初始化与对称内存分配后，可使用以下算子搬运数据。除`torch.ops.symm_mem.npushmem_quiet`外，各接口的入参含义相同：`tensor`为本端对称张量，`peer`为对端在进程组中的rank编号（取值范围`[0, world_size)`，越界时报错）。

| 接口 | 说明 |
| --- | --- |
| `torch.ops.symm_mem.npushmem_put(tensor, peer)` | 同步put：将本端对称张量整块写入peer端对应的对称张量。 |
| `torch.ops.symm_mem.npushmem_get(tensor, peer)` | 同步get：将peer端对应的对称张量整块读入本端对称张量。 |
| `torch.ops.symm_mem.npushmem_put_nbi(tensor, peer)` | 非阻塞put：提交前同步调用方当前NPU stream（等待其已入队工作完成），随后提交搬运；本次搬运完成由`npushmem_quiet`保证。 |
| `torch.ops.symm_mem.npushmem_get_nbi(tensor, peer)` | 非阻塞get：提交前同步调用方当前NPU stream（等待其已入队工作完成），随后提交搬运；本次搬运完成由`npushmem_quiet`保证。 |
| `torch.ops.symm_mem.npushmem_quiet(tensor)` | 等待本端此前全部NBI提交完成；入参张量仅用于确定设备。 |
| `torch.ops.symm_mem.nvshmem_put(tensor, peer)` | 废弃别名：告警一次后转发至`npushmem_put`。 |
| `torch.ops.symm_mem.nvshmem_get(tensor, peer)` | 废弃别名：告警一次后转发至`npushmem_get`。 |

> [!NOTE]
>
> - `npushmem_*`数据搬运算子仅支持连续张量的整块搬运，入参须为通过`symm_mem.empty`分配并完成`rendezvous`映射的连续张量。算子按字节整块搬运数据，对数据类型无限制，不支持偏移、切片或非连续视图。如需搬运非连续数据，按方向分别处理：put方向（`npushmem_put`/`npushmem_put_nbi`）先以`symm_mem.empty`创建同形状的对称张量，通过`copy_`将数据拷贝入该张量后再调用搬运算子；get方向（`npushmem_get`/`npushmem_get_nbi`）先调用搬运算子将数据拉入临时对称张量，同步算子返回后（nbi需`npushmem_quiet`返回后）再通过`copy_`拷贝回用户的非连续目标张量。
> - 调用方进程自`npushmem_put_nbi`/`npushmem_get_nbi`提交成功起，至`npushmem_quiet`返回前，对应缓冲区处于传输在途状态，不得复用：put的本端源缓冲区不得修改（传输引擎可能仍在读取），get的本端目的缓冲区不得读取（数据可能尚未完全写入，读取将得到旧值）。
> - RMA引擎不维护两端设备缓存的冲刷与失效。使用`npushmem_*`搬运算子时，接收端在消费远端写入的数据前，请勿对该缓冲区先本地写入再读取：残留的有效缓存行可能遮蔽远端写入的数据，导致读取到本端旧值。本端全程未写入过的缓冲区，读取结果即为远端写入的数据。

### 缓冲区视图与信号同步接口

通过`hdl = symm_mem.rendezvous(tensor, group=dist.group.WORLD)`获取句柄后，可使用以下接口查询进程组名称、获取对端内存视图并在NPU流上进行跨rank同步。其中`rank`、`dst_rank`、`src_rank`均为句柄所属通信组内的rank编号（取值范围`[0, hdl.world_size)`，超出范围时会出现报错）：

| 接口 | 说明 |
| --- | --- |
| `hdl.group_name` | 只读字符串属性，返回调用`symm_mem.rendezvous`建立映射时使用的进程组名称。同一张量在不同进程组中建立映射时，各句柄分别返回对应的组名。仅PyTorch 2.16.0及以上版本支持该属性。 |
| `hdl.get_buffer(rank, sizes, dtype, storage_offset=0)` | 返回指向组内指定`rank`对称数据缓冲区的`Tensor`视图，对该`Tensor`的读写会直接访问`rank`的对称内存。`sizes`为视图形状，`dtype`为数据类型，`storage_offset`为按`dtype`元素个数计的起始偏移（默认为`0`）。 |
| `hdl.get_signal_pad(rank, sizes=[], dtype=None, storage_offset=0)` | 返回指向组内指定`rank`信号区的`Tensor`视图。`dtype`默认为`torch.uint32`；`sizes`为空时返回覆盖整块信号区的一维视图，`storage_offset`按元素个数计。 |
| `hdl.put_signal(dst_rank, channel=0, timeout_ms=0)` | 在当前NPU流上向`dst_rank`发送信号：等待同流前序写入完成后，将`dst_rank`信号区中对应槽位从`0`原子置为`1`；若该槽位仍为`1`（上一条信号尚未被`dst_rank`等待处理），则在设备侧轮询等待直至槽位变为`0`。 |
| `hdl.wait_signal(src_rank, channel=0, timeout_ms=0)` | 在当前NPU流上等待来自`src_rank`的信号：在设备侧轮询本端信号区中对应槽位，待其变为`1`后原子清零为`0`，再放行同流后续算子执行，保证后续读取能看到`src_rank`发送信号前写入的数据。 |
| `hdl.barrier(channel=0, timeout_ms=0)` | 在当前NPU流上同步通信组内的所有rank：各rank在指定`channel`上向其余每个rank发送信号，并等待所有对端信号到达后再继续执行同流后续任务（单rank组直接完成）。 |

同步接口的参数与执行方式说明如下：

- **`channel`（信号通道）**：默认值为`0`，取值范围为`[0, hdl.signal_pad_size // (4 * hdl.world_size))`，超出范围时会出现报错。每个通道在各rank信号区中占用`hdl.world_size`个`uint32`槽位：`put_signal(dst_rank, channel)`写入`dst_rank`信号区的第`channel * hdl.world_size + hdl.rank`个槽位，`wait_signal(src_rank, channel)`等待并清零本端信号区的第`channel * hdl.world_size + src_rank`个槽位。不同通道互不干扰，可用于区分不同的同步阶段（例如用`channel=1`通知“数据已写入”，用`channel=2`确认“数据已读完”）。
- **`timeout_ms`（设备侧超时）**：单位为毫秒，默认值为`0`（不启用超时检查）。设置为正整数时，若设备侧等待信号的时间超过`timeout_ms`（`barrier`中对每个对端rank的发送阶段与等待阶段分别计时），内核会打印超时日志并触发设备侧Trap，终止当前流任务，避免死锁时无限挂起。
- **异步下发与流序执行**：`put_signal`、`wait_signal`和`barrier`在CPU侧仅向当前NPU流下发同步内核并立即返回`None`，不会阻塞Host线程；实际信号更新与等待在当前NPU流上按提交顺序执行。

> [!NOTE]
>
> - `get_buffer`与`get_signal_pad`中的`storage_offset`均按目标`dtype`的元素个数（而非字节数）计算，偏移与视图元素占用的总字节数不得超出数据缓冲区大小或`hdl.signal_pad_size`。使用视图期间需保持原对称张量或`hdl`存活。当原对称张量、`hdl`及所有视图引用全部删除时，TorchNPU会先等待该NPU上已提交的流任务执行完毕，再释放底层对称内存，因此调用异步`hdl.barrier()`后可直接执行`del`释放相关对象，无需额外手动同步设备。请在所有rank释放对称内存相关对象后再调用`destroy_process_group`。
> - 同一`channel`共用信号区中的同一组槽位：通信组内各rank调用`barrier`的次数和顺序必须一致，且不要在同一`channel`上混用未配对完成的`put_signal`/`wait_signal`与`barrier`；若通过`get_signal_pad`手动修改信号区数据，请使用单独的通道区域，避免覆盖`put_signal`、`wait_signal`或`barrier`正在使用的通道槽位。
> - `wait_signal`将信号槽从`1`清零为`0`仅代表接收端已收到信号，此时后续的读取算子可能仍在流上执行，尚未读完缓冲区数据；一旦槽位清零，发送端在同一`channel`上的下一次`put_signal`便可以继续写入信号。因此循环复用同一块缓冲区时，接收端读完数据后需通过另一`channel`向发送端回发信号（或调用`barrier`），发送端收到确认后再覆盖写入下一轮数据。若在不同NPU流之间交替使用对称内存与信号接口，需通过`torch.npu.Event`或流同步保证先后顺序。

## 使用样例

### 样例一：非阻塞单边搬运（npushmem\_put\_nbi / npushmem\_quiet）

以下示例采用单机多进程、每个进程使用一张NPU的方式，rank 0向rank 1单边写入数据。接收端（rank 1）的缓冲区在本进程内从未被写入，读取结果即为rank 0写入的数据。将代码保存为`npushmem_ops_example.py`：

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
        # quiet返回后，此前提交的nbi搬运均已完成。
        torch.ops.symm_mem.npushmem_quiet(tensor)
    dist.barrier()
    if dist.get_rank() == 1:
        # 本进程未写入该缓冲区，读取结果即对端写入的数据。
        expected = torch.full((numel,), 3.0, device=device)
        assert torch.equal(tensor, expected)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

> [!NOTE]
>
> 需在已完成CANN环境初始化且具备至少两张可用NPU的环境中执行：
>
> ```bash
> torchrun --standalone --nproc_per_node=2 npushmem_ops_example.py
> ```

### 样例二：映射对端缓冲区与跨rank流上同步（get\_buffer / put\_signal / wait\_signal / barrier）

以下示例演示在独立NPU流上的双卡多轮生产-消费同步机制：rank 1通过`hdl.get_buffer`获取rank 0对称缓冲区的Tensor视图，并在每轮迭代中直接向rank 0内存写入新数据。随后，rank 1在`channel=1`上调用`put_signal`通知rank 0读取数据，并在`channel=2`上调用`wait_signal`等待rank 0的读取确认，确认完成后进入下一轮覆盖写入。循环前后通过`hdl.barrier`对齐双rank的执行进度。将代码保存为`npushmem_signal_sync_example.py`：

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

    # 获取本端信号区视图，核对默认类型与容量。
    signal_pad = hdl.get_signal_pad(hdl.rank)
    assert signal_pad.dtype == torch.uint32
    assert signal_pad.numel() == hdl.signal_pad_size // 4

    torch.npu.synchronize(device)
    work_stream = torch.npu.Stream()
    with torch.npu.stream(work_stream):
        # 等待rank 0的初始写入完成后，再开始跨rank写入。
        hdl.barrier(channel=0, timeout_ms=15000)
        rank0_buf = hdl.get_buffer(0, (numel,), torch.float32)

        for step in range(1, 5):
            value = float(step * 10)
            if hdl.rank == 1:
                rank0_buf.fill_(value)
                hdl.put_signal(dst_rank=0, channel=1, timeout_ms=15000)
                # 等待rank 0读完当前轮数据后再覆盖写入下一轮数据。
                hdl.wait_signal(src_rank=0, channel=2, timeout_ms=15000)
            elif hdl.rank == 0:
                hdl.wait_signal(src_rank=1, channel=1, timeout_ms=15000)
                expected = torch.full((numel,), value, dtype=torch.float32, device=device)
                assert torch.equal(rank0_buf, expected)
                hdl.put_signal(dst_rank=1, channel=2, timeout_ms=15000)

        hdl.barrier(channel=0, timeout_ms=15000)

    # 先删除视图、句柄和对称张量；最后一个引用释放时会自动等待设备流任务执行完毕。
    del rank0_buf, signal_pad, hdl, tensor
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

> [!NOTE]
>
> 需在已完成CANN环境初始化且具备至少两张可用NPU的环境中执行：
>
> ```bash
> torchrun --standalone --nproc_per_node=2 npushmem_signal_sync_example.py
> ```

## 约束说明

- `npushmem_put_nbi`/`npushmem_get_nbi`依赖CANN/shmem（libshmem）release/v1.7.0及以上版本；`npushmem_put`/`npushmem_get`及`npushmem_quiet`对libshmem版本无额外要求。具体请以所用CANN版本的配套说明为准。
- `put_signal`、`wait_signal`和`barrier`支持CANN 9.2.0及以上版本。源码构建阶段，需配置目标架构环境变量`NPU_SYMM_MEM_ARCH`（如`dav-3510`），并使用能够编译该架构信号内核的配套`bisheng`编译器。如果安装包未包含信号内核，调用这三个接口时会提示重新编译，具体配置方式请参见[源码编译](../../../installation_guide/building_from_source.md#symm_mem_build)。
<!-- npu="950" id1 -->
- 仅<term>Ascend 950PR&950DT系列产品</term>支持NPUSHMEM对称内存。
<!-- end id1 -->
