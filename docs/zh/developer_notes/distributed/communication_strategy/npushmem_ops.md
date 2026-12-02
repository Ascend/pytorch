# NPUSHMEM对称内存读写

## 简介

本文档介绍TorchNPU对称内存读写算子。对称内存（symmetric memory）要求进程组内各rank分配大小相同的缓冲区，并相互持有对端缓冲区的地址映射。npushmem读写算子在此之上提供单边（one-sided）数据搬运：发起端直接读写对端缓冲区，无需对端参与集合通信。

算子提供同步（流序）与非阻塞（NBI，Non-Blocking Implicit，隐式非阻塞）两种提交形态，其中非阻塞形态配合`npushmem_quiet`统一等待完成，适用于rank间直接搬运对称内存数据的场景。

## 使用场景

当需要在进程组内以单边方式直接读写对端的对称内存缓冲区、无需集合通信参与时，可以使用该特性。对于搬运与计算重叠的流水场景，可将多个搬运以非阻塞方式提交，再通过一次quiet统一等待；由于非阻塞算子提交前会同步调用方当前NPU stream，可在提交后于该流上继续安排计算（或在其它流上执行工作），使这些计算与搬运重叠。

## 使用指导

完成进程组初始化与对称内存分配后，使用以下算子搬运数据。各接口的入参含义相同：`tensor`为本端对称张量，`peer`为对端在进程组中的rank编号（取值范围`[0, world_size)`，越界时报错）。

| 接口 | 说明 |
| --- | --- |
| `torch.ops.symm_mem.npushmem_put(tensor, peer)` | 同步put：将本端对称张量整块写入peer端的同分配。 |
| `torch.ops.symm_mem.npushmem_get(tensor, peer)` | 同步get：将peer端同分配整块读入本端对称张量。 |
| `torch.ops.symm_mem.npushmem_put_nbi(tensor, peer)` | 非阻塞put：提交前同步调用方当前NPU stream（等待其已入队工作完成），随后提交搬运；本次搬运完成由`npushmem_quiet`保证。 |
| `torch.ops.symm_mem.npushmem_get_nbi(tensor, peer)` | 非阻塞get：提交前同步调用方当前NPU stream（等待其已入队工作完成），随后提交搬运；本次搬运完成由`npushmem_quiet`保证。 |
| `torch.ops.symm_mem.npushmem_quiet(tensor)` | 等待本端此前全部nbi提交完成；入参张量仅用于确定设备。 |
| `torch.ops.symm_mem.nvshmem_put(tensor, peer)` | 废弃别名：告警一次后转发至`npushmem_put`。 |
| `torch.ops.symm_mem.nvshmem_get(tensor, peer)` | 废弃别名：告警一次后转发至`npushmem_get`。 |

使用前请按顺序完成以下步骤：

1. 调用`torch.distributed.init_process_group`（HCCL后端）初始化进程组；
2. 调用`torch.distributed._symmetric_memory.enable_symm_mem_for_group`启用组内对称内存；
3. 调用`symm_mem.empty`分配对称张量；
4. 调用`symm_mem.rendezvous`建立组内地址映射。

对称内存堆大小默认为1 GiB，可通过环境变量[NPU\_SHMEM\_SYMMETRIC\_SIZE](../../../api/environment_variable/memory_management/NPU_SHMEM_SYMMETRIC_SIZE.md)配置。

## 使用样例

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

    group_name = dist.group.WORLD.group_name
    symm_mem.enable_symm_mem_for_group(group_name)
    numel = 16 * 1024 * 1024
    tensor = symm_mem.empty(numel, dtype=torch.float, device=device)
    symm_mem.rendezvous(tensor, group=group_name)

    if dist.get_rank() == 0:
        tensor.fill_(3.0)
        torch.ops.symm_mem.npushmem_put_nbi(tensor, 1)
        # quiet返回后，此前提交的nbi搬运均已完成。
        torch.ops.symm_mem.npushmem_quiet(tensor)
    dist.barrier()
    if dist.get_rank() == 1:
        # 本进程未写入该缓冲，读取结果即对端写入的数据。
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

## 约束说明

- `npushmem_put_nbi`/`npushmem_get_nbi`依赖CANN/shmem（libshmem）release/v1.7.0及以上版本；`npushmem_put`/`npushmem_get`及`npushmem_quiet`对libshmem版本无额外要求。具体请以所用CANN版本的配套说明为准。
- 数据搬运算子仅支持连续张量的整块搬运，入参须为通过`symm_mem.empty`分配并完成`rendezvous`映射的连续张量。算子按字节整块搬运数据，对数据类型无限制，不支持偏移、切片或非连续视图。如需搬运非连续数据，按方向分别处理：put方向（`npushmem_put`/`npushmem_put_nbi`）先以`symm_mem.empty`创建同形状的对称张量，通过`copy_`将数据拷贝入该张量后再调用搬运算子；get方向（`npushmem_get`/`npushmem_get_nbi`）先调用搬运算子将数据拉入临时对称张量，同步算子返回后（nbi需`npushmem_quiet`返回后）再通过`copy_`拷贝回用户的非连续目标张量。
- 调用方进程自`npushmem_put_nbi`/`npushmem_get_nbi`提交成功起，至`npushmem_quiet`返回前，对应缓冲区处于传输在途状态，不得复用：put的本端源缓冲区不得修改（传输引擎可能仍在读取），get的本端目的缓冲区不得读取（数据可能尚未完全写入，读取将得到旧值）。
- RMA引擎不维护两端设备缓存的冲刷与失效。接收端在消费远端写入的数据前，请勿对该缓冲区先本地写入再读取：残留的有效缓存行可能遮蔽远端写入的数据，导致读取到本端旧值。本端全程未写入过的缓冲区，读取结果即为远端写入的数据。
- 对称内存堆需覆盖进程内的全部对称分配，容量不足时`symm_mem.empty`分配失败并报错；堆大小在首次使用时确定，运行中修改环境变量不生效，默认值与配置方式参见[NPU\_SHMEM\_SYMMETRIC\_SIZE](../../../api/environment_variable/memory_management/NPU_SHMEM_SYMMETRIC_SIZE.md)。
<!-- npu="950" id1 -->
- 仅<term>Ascend 950PR&950DT系列产品</term>支持NPUSHMEM对称内存读写。
<!-- end id1 -->
