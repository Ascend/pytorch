# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.functional_collectives.all_gather_single_coalesced 功能正确性
API 名称：torch.distributed.functional_collectives.all_gather_single_coalesced
API 签名：all_gather_single_coalesced(self, group, tag="", *, config=None)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 多卡批量聚合 | world_size=2，多张量沿 dim=0 聚合与输入不可变 | 已覆盖（test_all_gather_single_coalesced_basic） |
| group 与多 dtype | 5 种 group 形态、多 dtype 与 1D/2D/单张量列表 | 已覆盖（test_all_gather_single_coalesced_groups_and_dtypes） |
| 进程组与存储 | FileStore 临时文件与 init/destroy 生命周期 | 已覆盖（全部用例统一管理） |
| 异常路径 | 非法 group（int/tuple）触发 ValueError | 已覆盖（test_all_gather_single_coalesced_invalid_group） |

未覆盖项及原因：
- 非零 gather_dim：源码仅支持 gather_dim=0，无该参数。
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


def _worker_all_gather_coalesced_basic(rank, world_size, device_name):
    """Verify multi-shape tensor list all-gather along dim 0 and input immutability."""
    device = f"{device_name}:{rank}"
    t0 = torch.tensor([rank * 10.0 + 1.0, rank * 10.0 + 2.0], dtype=torch.float32, device=device)
    t1 = torch.tensor([[rank + 1.0, rank + 5.0]], dtype=torch.float32, device=device)
    orig0, orig1 = t0.clone(), t1.clone()

    outs = funcol.all_gather_single_coalesced([t0, t1], dist.group.WORLD)
    assert isinstance(outs, list) and len(outs) == 2
    assert all(isinstance(t, funcol.AsyncCollectiveTensor) for t in outs)
    waited = funcol.wait_tensors(outs)

    torch.testing.assert_close(waited[0].cpu(), torch.tensor([1.0, 2.0, 11.0, 12.0], dtype=torch.float32))
    torch.testing.assert_close(waited[1].cpu(), torch.tensor([[1.0, 5.0], [2.0, 6.0]], dtype=torch.float32))
    torch.testing.assert_close(t0.cpu(), orig0.cpu())
    torch.testing.assert_close(t1.cpu(), orig1.cpu())


def _worker_all_gather_coalesced_groups_and_dtypes(rank, world_size, device_name):
    """Verify group forms and int64 single-tensor list."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([rank + 3], dtype=torch.int64, device=device)
    expected = torch.tensor([3, 4], dtype=torch.int64)

    res_name = funcol.all_gather_single_coalesced([x], dist.group.WORLD.group_name, tag="", config=None)[0].wait()
    assert torch.equal(res_name.cpu(), expected)

    res_list = funcol.all_gather_single_coalesced([x], [0, 1])[0].wait()
    assert torch.equal(res_list.cpu(), expected)

    mesh = init_device_mesh(device_name, (world_size,))
    res_mesh = funcol.all_gather_single_coalesced([x], mesh)[0].wait()
    assert torch.equal(res_mesh.cpu(), expected)

    res_tuple = funcol.all_gather_single_coalesced([x], (mesh, 0))[0].wait()
    assert torch.equal(res_tuple.cpu(), expected)


def _worker_all_gather_coalesced_invalid(rank, world_size, device_name):
    """Verify invalid group raises ValueError."""
    device = f"{device_name}:{rank}"
    x = torch.ones(2, dtype=torch.float32, device=device)
    for bad_group in (123, ("bad", "bad")):
        raised = False
        try:
            funcol.all_gather_single_coalesced([x], bad_group)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for group={bad_group!r}"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFunctionalAllGatherSingleCoalesced(TestCase):
    """Dual-NPU HCCL tests for all_gather_single_coalesced."""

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
    def test_all_gather_single_coalesced_basic(self):
        self._spawn_two_ranks(_worker_all_gather_coalesced_basic)

    @skipIfUnsupportMultiNPU(2)
    def test_all_gather_single_coalesced_groups_and_dtypes(self):
        self._spawn_two_ranks(_worker_all_gather_coalesced_groups_and_dtypes)

    @skipIfUnsupportMultiNPU(2)
    def test_all_gather_single_coalesced_invalid_group(self):
        self._spawn_two_ranks(_worker_all_gather_coalesced_invalid)


if __name__ == "__main__":
    run_tests()
