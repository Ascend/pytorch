import os
import datetime
import torch.distributed as dist
import torch
import torch_npu  # noqa: F401


def main():
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('npu:{}'.format(local_rank))
    torch.npu.set_device(device)
    dist.init_process_group(backend='hccl', rank=rank, world_size=2, timeout=datetime.timedelta(seconds=120))
    tensor = torch.tensor(1).npu()
    dist.all_reduce(tensor)
    if rank == 0:
        # Use incompatible dtypes to fail the NPU matmul before the next all-reduce.
        matrix = torch.ones((2, 2), device=device)
        torch.mm(matrix, matrix.bool())
        dist.all_reduce(tensor)


if __name__ == "__main__":
    main()
