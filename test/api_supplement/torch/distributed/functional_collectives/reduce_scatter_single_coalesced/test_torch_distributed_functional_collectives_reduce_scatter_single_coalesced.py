# -*- coding: utf-8 -*-
"""
测试目的：验证 reduce_scatter_single_coalesced 接口功能正确性
API 名称：torch.distributed.functional_collectives.reduce_scatter_single_coalesced
API 签名：reduce_scatter_single_coalesced(inputs, reduceOp, scatter_dim, group, tag="", *, config=None)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 批量归约分片 | 混合 scatter_dim=[0, 1]、sum/avg 与原张量不变 | 已覆盖（test_reduce_scatter_single_coalesced_ops） |
| group 与多 dtype | 5 种 group、float32/int64 与单张量列表 | 已覆盖（test_reduce_scatter_single_coalesced_groups_and_dtypes） |
| 进程组与存储 | FileStore 临时文件与 init/destroy 生命周期 | 已覆盖（全部用例统一管理） |
| 异常路径 | 长度不匹配/维度不可整除/非法 group 触发异常 | 已覆盖（test_reduce_scatter_single_coalesced_invalid） |

未覆盖项及原因：
- 自定义 config：内部透传字典，已覆盖默认 config=None。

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


def _worker_reduce_scatter_coalesced_ops(rank, world_size, device_name):
    """Verify sum/avg with mixed scatter_dims [0, 1] and tensor immutability."""
    device = f"{device_name}:{rank}"
    if rank == 0:
        t0 = torch.tensor([[1.0, 2.0], [10.0, 20.0]], dtype=torch.float32, device=device)
        t1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=device)
    else:
        t0 = torch.tensor([[3.0, 4.0], [30.0, 40.0]], dtype=torch.float32, device=device)
        t1 = torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.float32, device=device)
    orig0, orig1 = t0.clone(), t1.clone()

    # Pass fresh list because scatter_dim != 0 replaces inputs[idx] in place
    outs = funcol.reduce_scatter_single_coalesced([t0, t1], "sum", [0, 1], dist.group.WORLD)
    assert isinstance(outs, list) and len(outs) == 2
    assert all(isinstance(t, funcol.AsyncCollectiveTensor) for t in outs)
    waited = funcol.wait_tensors(outs)

    exp0 = torch.tensor([[4.0, 6.0]] if rank == 0 else [[40.0, 60.0]], dtype=torch.float32)
    exp1 = torch.tensor([[6.0], [10.0]] if rank == 0 else [[8.0], [12.0]], dtype=torch.float32)
    torch.testing.assert_close(waited[0].cpu(), exp0)
    torch.testing.assert_close(waited[1].cpu(), exp1)
    torch.testing.assert_close(t0.cpu(), orig0.cpu())
    torch.testing.assert_close(t1.cpu(), orig1.cpu())

    # avg with uppercase/lowercase reduceOp
    waited_avg = funcol.wait_tensors(
        funcol.reduce_scatter_single_coalesced([t0, t1], "avg", [0, 1], dist.group.WORLD)
    )
    torch.testing.assert_close(waited_avg[0].cpu(), exp0 / 2.0)
    torch.testing.assert_close(waited_avg[1].cpu(), exp1 / 2.0)


def _worker_reduce_scatter_coalesced_groups_and_dtypes(rank, world_size, device_name):
    """Verify group forms and int64 single-tensor list."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([rank + 1, rank + 10], dtype=torch.int64, device=device)
    expected = torch.tensor([3] if rank == 0 else [21], dtype=torch.int64)

    res_name = funcol.reduce_scatter_single_coalesced(
        [x], "SUM", [0], dist.group.WORLD.group_name, tag="", config=None
    )[0].wait()
    assert torch.equal(res_name.cpu(), expected)

    res_list = funcol.reduce_scatter_single_coalesced([x], "sum", [0], [0, 1])[0].wait()
    assert torch.equal(res_list.cpu(), expected)

    mesh = init_device_mesh(device_name, (world_size,))
    res_mesh = funcol.reduce_scatter_single_coalesced([x], "sum", [0], mesh)[0].wait()
    assert torch.equal(res_mesh.cpu(), expected)

    res_tuple = funcol.reduce_scatter_single_coalesced([x], "sum", [0], (mesh, 0))[0].wait()
    assert torch.equal(res_tuple.cpu(), expected)


def _worker_reduce_scatter_coalesced_invalid(rank, world_size, device_name):
    """Verify length mismatch, non-divisible dim, and invalid group raise errors."""
    device = f"{device_name}:{rank}"
    x_even = torch.ones((2, 2), dtype=torch.float32, device=device)
    x_odd = torch.ones((3, 2), dtype=torch.float32, device=device)

    for args in (([x_even], "sum", [0, 0], dist.group.WORLD), ([x_odd], "sum", [0], dist.group.WORLD)):
        raised = False
        try:
            funcol.reduce_scatter_single_coalesced(*args)
        except AssertionError:
            raised = True
        assert raised, f"Expected AssertionError for args={args[2]}"

    raised_val = False
    try:
        funcol.reduce_scatter_single_coalesced([x_even], "sum", [0], 123)
    except ValueError:
        raised_val = True
    assert raised_val, "Expected ValueError for invalid group"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFunctionalReduceScatterSingleCoalesced(TestCase):
    """Dual-NPU HCCL tests for reduce_scatter_single_coalesced."""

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
    def test_reduce_scatter_single_coalesced_ops(self):
        self._spawn_two_ranks(_worker_reduce_scatter_coalesced_ops)

    @skipIfUnsupportMultiNPU(2)
    def test_reduce_scatter_single_coalesced_groups_and_dtypes(self):
        self._spawn_two_ranks(_worker_reduce_scatter_coalesced_groups_and_dtypes)

    @skipIfUnsupportMultiNPU(2)
    def test_reduce_scatter_single_coalesced_invalid(self):
        self._spawn_two_ranks(_worker_reduce_scatter_coalesced_invalid)


if __name__ == "__main__":
    run_tests()
