# -*- coding: utf-8 -*-
"""
测试目的：验证 AsyncCollectiveTensor.tolist 接口功能正确性
API 名称：torch.distributed.functional_collectives.AsyncCollectiveTensor.tolist
API 签名：AsyncCollectiveTensor.tolist(self)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 多卡异步转列表 | world_size=2，HCCL/NCCL 异步结果转 Python 值 | 已覆盖（test_acs_tolist_shapes_and_sync） |
| 同步状态与边界 | trigger_wait 清零 work；0D 标量/空张量/多 dtype | 已覆盖（test_acs_tolist_shapes_and_sync） |
| 进程组与存储 | FileStore 临时文件与 init/destroy 生命周期 | 已覆盖（test_acs_tolist_shapes_and_sync） |
| 异常路径 | 传入多余位置参数触发 TypeError | 已覆盖（test_acs_tolist_invalid_args） |

未覆盖项及原因：
- 无

注意：多卡用例在 NPU/CUDA 环境运行，通信结果以各 rank 的期望数值为 Golden；
     device_count < 2 时以 self.skipTest 归入「环境不具备」，不伪造对照。
"""
import os
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.distributed.functional_collectives as funcol
import torch.multiprocessing as mp

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

DEVICE_NAME = "cpu"
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401

        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    except (ImportError, AttributeError):
        DEVICE_NAME = None
    if DEVICE_NAME is None:
        if not torch.cuda.is_available():
            raise RuntimeError("No available NPU or GPU device.")
        DEVICE_NAME = "cuda"

try:
    from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

    def skipIfUnsupportMultiNPU(n):
        def deco(fn):
            return fn

        return deco


BACKEND = "hccl" if DEVICE_NAME == "npu" else "nccl"


def _get_device_count(device_name):
    if device_name == "npu":
        return torch.npu.device_count()
    if device_name == "cuda":
        return torch.cuda.device_count()
    return 0


def _init_dist_process(rank, world_size, fn, backend=BACKEND, device_name=DEVICE_NAME, file_name=None):
    """Initialize process group with per-test FileStore and invoke worker fn."""
    if device_name == "npu":
        torch.npu.set_device(rank)
    else:
        torch.cuda.set_device(rank)

    store = dist.FileStore(file_name, world_size)
    dist.init_process_group(backend, rank=rank, world_size=world_size, store=store)
    try:
        fn(rank, world_size, device_name)
    finally:
        dist.destroy_process_group()


def _worker_acs_tolist_shapes_and_sync(rank, world_size, device_name):
    """Verify tolist() triggers wait, clears work registry, and returns Python values."""
    device = f"{device_name}:{rank}"

    # 1. 2D float32
    x2d = torch.tensor([[rank + 1.0, rank + 2.0], [rank + 3.0, rank + 4.0]], dtype=torch.float32, device=device)
    acs2d = funcol.all_reduce(x2d, "sum", dist.group.WORLD)
    assert acs2d.completed is False
    assert torch._C._distributed_c10d._get_work_registry_size() > 0

    res2d = acs2d.tolist()
    assert acs2d.completed is True
    assert torch._C._distributed_c10d._get_work_registry_size() == 0
    assert res2d == [[3.0, 5.0], [7.0, 9.0]]

    # 2. 1D int64 via all_gather_single
    x1d = torch.tensor([rank + 5], dtype=torch.int64, device=device)
    res1d = funcol.all_gather_single(x1d, 0, dist.group.WORLD).tolist()
    assert res1d == [5, 6]

    # 3. 0D scalar tensor -> Python scalar
    x0d = torch.tensor(rank + 10, dtype=torch.int64, device=device)
    res0d = funcol.all_reduce(x0d, "sum", dist.group.WORLD).tolist()
    assert res0d == 21

    # 4. Empty tensor -> []
    x_empty = torch.empty((0,), dtype=torch.float32, device=device)
    res_empty = funcol.all_reduce(x_empty, "sum", dist.group.WORLD).tolist()
    assert res_empty == []


def _worker_acs_tolist_invalid_args(rank, world_size, device_name):
    """Verify extra positional args to tolist() raise TypeError."""
    device = f"{device_name}:{rank}"
    x = torch.ones(2, dtype=torch.float32, device=device)
    acs = funcol.all_reduce(x, "sum", dist.group.WORLD)
    raised = False
    try:
        acs.tolist(1)
    except TypeError:
        raised = True
    assert raised, "Expected TypeError when passing extra argument to tolist()"
    acs.wait()


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestAsyncCollectiveTensorTolist(TestCase):
    """Dual-NPU HCCL tests for AsyncCollectiveTensor.tolist."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME

    def _spawn_two_ranks(self, worker_fn):
        if self.device_name not in ("npu", "cuda"):
            self.skipTest("No NPU or CUDA accelerator available")
        if _get_device_count(self.device_name) < 2:
            self.skipTest("At least 2 accelerator devices are required")

        world_size = 2
        with tempfile.NamedTemporaryFile(delete=False) as f:
            file_name = f.name
        try:
            mp.spawn(
                _init_dist_process,
                args=(world_size, worker_fn, BACKEND, self.device_name, file_name),
                nprocs=world_size,
                join=True,
            )
        finally:
            if os.path.exists(file_name):
                os.unlink(file_name)

    @skipIfUnsupportMultiNPU(2)
    def test_acs_tolist_shapes_and_sync(self):
        self._spawn_two_ranks(_worker_acs_tolist_shapes_and_sync)

    @skipIfUnsupportMultiNPU(2)
    def test_acs_tolist_invalid_args(self):
        self._spawn_two_ranks(_worker_acs_tolist_invalid_args)


if __name__ == "__main__":
    run_tests()
