# TP Parallelism Strategy

## Introduction

Tensor Parallelism (TP) is a strategy used for large-scale distributed training in PyTorch. It splits layers with weights (such as Linear and Attention) across multiple devices along specific dimensions for parallel computation, reducing per-card memory usage and per-card computation. It is typically deployed in single-machine multi-card scenarios, with communication completed through high-speed interconnection within a node. For large-scale cluster training, it is recommended to combine it with strategies such as FSDP and PP.

The core mechanism of TP relies on the parallelization capabilities provided by torch.distributed.tensor.parallel. Through parallelize_module combined with partitioning modes such as ColwiseParallel and RowwiseParallel, the weight matrices are split by column or by row and distributed to different devices, supporting the training of larger-scale models while maintaining the mathematical equivalence of the model.

In addition, TP is often combined with FSDP2 to form two-dimensional parallelism: multiple cards in a single machine are grouped into one TP group, within which communication is performed through high-speed interconnection in the node; in the cross-machine direction, FSDP is responsible for parameter sharding and All-Gather, and the amount of cross-machine communication data is significantly reduced with TP partitioning, thereby reducing the impact of communication latency and meeting the training needs of models of different scales.

To systematically understand the design and usage of TP, it is recommended to start with the [PyTorch TP Example Tutorial](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html) to master the standard practices. Interface details can be found in the [API Documentation](https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html).

## Application Scenarios

It mainly applies to single-machine multi-card scenarios (high-speed interconnection within a node). For cross-machine large-scale training, it is recommended to combine it with strategies such as FSDP2 and PP.

## Usage Guide

When using TP on TorchNPU, you only need to set the communication backend to `hccl`; the rest of the usage is consistent with native PyTorch TP. `import torch_npu` automatically adapts through the patching mechanism, and users do not need to modify the original code logic except for device-related calls.

## Usage Examples

The following example uses torch.nn.Sequential to build a simple 4-layer Linear model and trains it for 5 steps on TorchNPU using the parallelize_module API of tensor parallelism (TP). The weights of each Linear layer are split layer by layer through ColwiseParallel and RowwiseParallel and stored on each NPU chip to reduce per-card memory usage. Assume the code is train_tp.py and start it with `torchrun --nproc_per_node=4 train_tp.py`.

```python
import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
import torch_npu
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    RowwiseParallel,
    parallelize_module,
)

SEED = 42
HIDDEN = 512
NUM_LAYERS = 4
STEPS = 5
BATCH = 32

def main():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    # Change: the backend is changed from "nccl" to "hccl".
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    torch.npu.set_device(local_rank)

    torch.manual_seed(SEED)
    torch.npu.manual_seed(SEED)

    assert HIDDEN % world_size == 0, "The hidden dimension must be divisible by the number of cards"

    layers = nn.ModuleList([nn.Linear(HIDDEN, HIDDEN) for _ in range(NUM_LAYERS)])
    model = nn.Sequential(*layers).npu()

    mesh = init_device_mesh("npu", (world_size,))

    for i, layer in enumerate(model):
        if i % 2 == 0:
            parallelize_module(layer, mesh, ColwiseParallel())
        else:
            parallelize_module(layer, mesh, RowwiseParallel())

    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=5e-3)

    gen = torch.Generator().manual_seed(SEED + 1)
    x = torch.randn(BATCH, HIDDEN, generator=gen).npu()
    labels = torch.randn(BATCH, HIDDEN, generator=gen).npu()

    for step in range(STEPS):
        loss = loss_fn(model(x), labels)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        loss_vec = loss.detach().reshape(1)
        gathered = [torch.empty_like(loss_vec) for _ in range(world_size)]
        dist.all_gather(gathered, loss_vec)
        if rank == 0:
            vals = ", ".join(f"{g.item():.6f}" for g in gathered)
            print(f"Step {step}: loss(by rank 0..{world_size - 1}) = [{vals}]", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

## Constraints

When performing TP, ensure that the feature dimensions to be split (such as the hidden layer dimension and the number of attention heads) can be divided evenly by the number of cards in the TP group; otherwise, the forward computation reports an error due to mismatched shard shapes.
