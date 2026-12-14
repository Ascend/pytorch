# PP Parallelism Strategy

## Introduction

Pipeline Parallelism (PP) is a pipeline parallelism strategy used for large-scale distributed training in PyTorch. It splits the model by layers into multiple stages, places each stage on a different device, and splits the input data into multiple micro-batches during training so that each stage processes different micro-batches in parallel in a pipeline manner, reducing per-card device memory usage. It applies to various training scenarios from single-machine multi-card to large-scale clusters.

The core mechanism of PP relies on the pipeline capabilities provided by torch.distributed.pipelining, which consists of two parts: the split frontend and the distributed runtime. The split frontend processes the model code, splits it into multiple model partitions, and captures the dataflow relationships between partitions. The distributed runtime executes each pipeline stage in parallel on different devices, handling tasks such as micro-batch splitting, scheduling, communication, and gradient propagation.

In addition, PP can be flexibly combined with strategies such as data parallelism (DDP, FSDP) and tensor parallelism (TP). For example, TorchTitan uses a "3D parallelism" combination of FSDP (for data parallelism), TP, and PP on Llama models.

To systematically understand the design and usage of PP, it is recommended to start with the [PyTorch PP Example Tutorial](https://docs.pytorch.org/tutorials/intermediate/pipelining_tutorial.html) to master the standard practices. Interface details can be found in the [API Documentation](https://docs.pytorch.org/docs/2.15/distributed.pipelining.html).

## Application Scenarios

It applies to various training scenarios from single-machine multi-card to large-scale clusters.

## Usage Guide

When using PP on TorchNPU, you only need to set the communication backend to `hccl`. The usage is consistent with native PyTorch PP. `import torch_npu` automatically adapts interfaces such as point-to-point communication through the patching mechanism, and users do not need to modify the original code logic except for device-related calls.

## Usage Examples

The following example uses torch.nn.Sequential to build a simple 4-layer Linear model and trains it for 5 steps on TorchNPU using the PipelineStage and ScheduleGPipe APIs of pipeline parallelism (PP). The model is split by layers into multiple stages and distributed across NPU chips. Each card only stores and computes the layers it is responsible for on the NPU, and activations are passed between stages through point-to-point communication, reducing per-card device memory usage. Assume the code file is train_pp.py and start it by executing `torchrun --nproc_per_node=4 train_pp.py`.

```python
import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
import torch_npu
from torch.distributed.pipelining import PipelineStage, ScheduleGPipe

SEED = 42
HIDDEN = 512
NUM_LAYERS = 4
STEPS = 5
BATCH = 32
NUM_MICROBATCHES = 4


def main():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    # Change: the backend is changed from "nccl" to "hccl".
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    torch.npu.set_device(local_rank)

    torch.manual_seed(SEED)
    torch.npu.manual_seed(SEED)

    assert NUM_LAYERS % world_size == 0, "The number of layers must be divisible by the number of cards"
    layers_per_stage = NUM_LAYERS // world_size

    layers = [nn.Linear(HIDDEN, HIDDEN) for _ in range(NUM_LAYERS)]
    start = rank * layers_per_stage
    stage_layers = layers[start : start + layers_per_stage]
    model = nn.Sequential(*stage_layers).npu()

    device = torch.device(f"npu:{local_rank}")

    stage = PipelineStage(model, rank, world_size, device)
    schedule = ScheduleGPipe(stage, NUM_MICROBATCHES, loss_fn=nn.MSELoss())
    optimizer = optim.Adam(model.parameters(), lr=5e-3)

    gen = torch.Generator().manual_seed(SEED + 1)
    x = torch.randn(BATCH, HIDDEN, generator=gen).npu()
    labels = torch.randn(BATCH, HIDDEN, generator=gen).npu()

    for step in range(STEPS):
        if stage.is_first:
            schedule.step(x)
        elif stage.is_last:
            losses = []
            schedule.step(target=labels, losses=losses)
        else:
            schedule.step()
        optimizer.step()
        optimizer.zero_grad()

        if stage.is_last:
            step_loss = sum(l.item() for l in losses) / len(losses)
            print(f"Step {step}: loss = {step_loss:.6f}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

## Constraints

This example splits the model by evenly dividing the layers, which requires the number of model layers to be divisible by the number of cards. Otherwise, the code fails the assertion at startup. If you need different numbers of layers for each stage, you can allocate them as needed during manual splitting.
