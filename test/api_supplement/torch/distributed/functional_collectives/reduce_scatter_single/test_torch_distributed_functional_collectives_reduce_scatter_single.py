# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.functional_collectives.reduce_scatter_single 接口功能正确性
API 名称：torch.distributed.functional_collectives.reduce_scatter_single
API 签名：reduce_scatter_single(self, reduceOp, scatter_dim, group, tag="", *, config=None)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 归约分片与维度 | sum/SUM/avg、scatter_dim=0/1 与输入不可变性 | 已覆盖（test_reduce_scatter_single_ops_and_dims） |
| group 与边界 dtype | 4 种 group 形态、float32/int64 与空张量边界 | 已覆盖（test_reduce_scatter_single_group_types_and_dtypes） |
| 进程组与存储 | FileStore 临时文件与 init/destroy 生命周期 | 已覆盖（全部用例统一管理） |
| 异常路径 | 维度不可整除(AssertionError)与非法 group | 已覆盖（test_reduce_scatter_single_invalid_inputs） |

未覆盖项及原因：
- 自定义 config 透传字典：内部配置项无公开稳定契约，已覆盖默认 config=None。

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
from torch.distributed.device_mesh import init_device_mesh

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


def _worker_reduce_scatter_ops_and_dims(rank, world_size, device_name):
    """Verify sum/avg, scatter_dim=0 and 1, AsyncCollectiveTensor, and immutability."""
    device = f"{device_name}:{rank}"
    if rank == 0:
        x = torch.tensor([[1.0, 2.0], [10.0, 20.0]], dtype=torch.float32, device=device)
    else:
        x = torch.tensor([[3.0, 4.0], [30.0, 40.0]], dtype=torch.float32, device=device)
    original = x.clone()

    # scatter_dim=0, sum: rank 0 gets [[4, 6]], rank 1 gets [[40, 60]]
    out_sum = funcol.reduce_scatter_single(x, "sum", scatter_dim=0, group=dist.group.WORLD)
    assert isinstance(out_sum, funcol.AsyncCollectiveTensor), "Expected AsyncCollectiveTensor"
    res_sum = out_sum.wait()
    expected_sum = torch.tensor([[4.0, 6.0]] if rank == 0 else [[40.0, 60.0]], dtype=torch.float32)
    torch.testing.assert_close(res_sum.cpu(), expected_sum)
    torch.testing.assert_close(x.cpu(), original.cpu())

    # Uppercase "SUM"
    out_upper = funcol.reduce_scatter_single(x, "SUM", scatter_dim=0, group=dist.group.WORLD).wait()
    torch.testing.assert_close(out_upper.cpu(), expected_sum)

    # avg
    out_avg = funcol.reduce_scatter_single(x, "avg", scatter_dim=0, group=dist.group.WORLD).wait()
    torch.testing.assert_close(out_avg.cpu(), expected_sum / 2.0)

    # scatter_dim=1: input (2, 2) -> chunk along dim 1 then stack on dim 0
    # sum across ranks is [[4, 6], [40, 60]]; rank 0 gets col 0 [[4], [40]], rank 1 gets col 1 [[6], [60]]
    out_d1 = funcol.reduce_scatter_single(x, "sum", scatter_dim=1, group=dist.group.WORLD).wait()
    expected_d1 = torch.tensor([[4.0], [40.0]] if rank == 0 else [[6.0], [60.0]], dtype=torch.float32)
    torch.testing.assert_close(out_d1.cpu(), expected_d1)

    # Negative scatter_dim=-1 -> same as scatter_dim=1
    out_neg = funcol.reduce_scatter_single(x, "sum", scatter_dim=-1, group=dist.group.WORLD).wait()
    torch.testing.assert_close(out_neg.cpu(), expected_d1)


def _worker_group_types_and_dtypes(rank, world_size, device_name):
    """Verify group forms, int64, and empty tensor."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([rank + 1, rank + 10], dtype=torch.int64, device=device)
    expected = torch.tensor([3] if rank == 0 else [21], dtype=torch.int64)

    out_name = funcol.reduce_scatter_single(x, "sum", 0, dist.group.WORLD.group_name).wait()
    assert torch.equal(out_name.cpu(), expected)

    out_list = funcol.reduce_scatter_single(x, "sum", 0, [0, 1], tag="", config=None).wait()
    assert torch.equal(out_list.cpu(), expected)

    mesh = init_device_mesh(device_name, (world_size,))
    out_mesh = funcol.reduce_scatter_single(x, "sum", 0, mesh).wait()
    assert torch.equal(out_mesh.cpu(), expected)

    out_tuple = funcol.reduce_scatter_single(x, "sum", 0, (mesh, 0)).wait()
    assert torch.equal(out_tuple.cpu(), expected)

    # Empty tensor (0 % 2 == 0)
    x_empty = torch.empty((0, 2), dtype=torch.float32, device=device)
    out_empty = funcol.reduce_scatter_single(x_empty, "sum", 0, dist.group.WORLD).wait()
    assert out_empty.shape == (0, 2)


def _worker_invalid_inputs(rank, world_size, device_name):
    """Verify non-divisible scatter_dim raises AssertionError and bad group raises ValueError."""
    device = f"{device_name}:{rank}"
    x_odd = torch.ones((3, 2), dtype=torch.float32, device=device)

    raised_assert = False
    try:
        funcol.reduce_scatter_single(x_odd, "sum", 0, dist.group.WORLD)
    except AssertionError:
        raised_assert = True
    assert raised_assert, "Expected AssertionError when scatter_dim is not divisible by group_size"

    x_even = torch.ones((2, 2), dtype=torch.float32, device=device)
    raised_val = False
    try:
        funcol.reduce_scatter_single(x_even, "sum", 0, 123)
    except ValueError:
        raised_val = True
    assert raised_val, "Expected ValueError for invalid group"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFunctionalReduceScatterSingle(TestCase):
    """Dual-NPU HCCL tests for torch.distributed.functional_collectives.reduce_scatter_single."""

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
    def test_reduce_scatter_single_ops_and_dims(self):
        self._spawn_two_ranks(_worker_reduce_scatter_ops_and_dims)

    @skipIfUnsupportMultiNPU(2)
    def test_reduce_scatter_single_group_types_and_dtypes(self):
        self._spawn_two_ranks(_worker_group_types_and_dtypes)

    @skipIfUnsupportMultiNPU(2)
    def test_reduce_scatter_single_invalid_inputs(self):
        self._spawn_two_ranks(_worker_invalid_inputs)


if __name__ == "__main__":
    run_tests()
