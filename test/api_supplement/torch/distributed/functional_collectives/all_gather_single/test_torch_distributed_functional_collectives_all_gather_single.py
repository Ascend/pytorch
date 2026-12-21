# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.functional_collectives.all_gather_single 接口功能正确性
API 名称：torch.distributed.functional_collectives.all_gather_single
API 签名：all_gather_single(self, gather_dim, group, tag="", *, config=None)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 多卡聚合与维度 | world_size=2，gather_dim=0/正非零/-1 与不可变性 | 已覆盖（test_all_gather_single_dims_and_immutability） |
| group 与边界 dtype | 4 种 group 形态、多 dtype、单元素与空张量 | 已覆盖（test_all_gather_single_group_types_and_dtypes） |
| 进程组与存储 | FileStore 临时文件与 init/destroy 生命周期 | 已覆盖（全部用例统一管理） |
| 异常路径 | 非法 group 类型触发 ValueError | 已覆盖（test_all_gather_single_invalid_group） |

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


def _worker_gather_dims_and_immutability(rank, world_size, device_name):
    """Verify gather_dim=0, positive non-zero dim, negative dim, and immutability."""
    device = f"{device_name}:{rank}"
    x = torch.tensor(
        [[rank * 10.0 + 1.0, rank * 10.0 + 2.0], [rank * 10.0 + 3.0, rank * 10.0 + 4.0]],
        dtype=torch.float32,
        device=device,
    )
    original = x.clone()

    # gather_dim=0 -> shape (4, 2)
    out_d0 = funcol.all_gather_single(x, gather_dim=0, group=dist.group.WORLD)
    assert isinstance(out_d0, funcol.AsyncCollectiveTensor), "Expected AsyncCollectiveTensor"
    res_d0 = out_d0.wait()
    expected_d0 = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0], [11.0, 12.0], [13.0, 14.0]],
        dtype=torch.float32,
    )
    torch.testing.assert_close(res_d0.cpu(), expected_d0)
    torch.testing.assert_close(x.cpu(), original.cpu())

    # gather_dim=1 -> shape (2, 4) (non-view cat path since shape[0]=2 != 1)
    out_d1 = funcol.all_gather_single(x, gather_dim=1, group=dist.group.WORLD)
    res_d1 = out_d1.wait() if isinstance(out_d1, funcol.AsyncCollectiveTensor) else out_d1
    expected_d1 = torch.tensor(
        [[1.0, 2.0, 11.0, 12.0], [3.0, 4.0, 13.0, 14.0]],
        dtype=torch.float32,
    )
    torch.testing.assert_close(res_d1.cpu(), expected_d1)

    # negative gather_dim=-1 -> same as gather_dim=1
    out_neg = funcol.all_gather_single(x, gather_dim=-1, group=dist.group.WORLD)
    res_neg = out_neg.wait() if isinstance(out_neg, funcol.AsyncCollectiveTensor) else out_neg
    torch.testing.assert_close(res_neg.cpu(), expected_d1)

    # gather_dim=1 with leading dim 1 (view path: shape=(1, 2) -> (1, 4))
    x_row = torch.tensor([[rank + 1.0, rank + 5.0]], dtype=torch.float32, device=device)
    out_row = funcol.all_gather_single(x_row, gather_dim=1, group=dist.group.WORLD)
    res_row = out_row.wait() if isinstance(out_row, funcol.AsyncCollectiveTensor) else out_row
    torch.testing.assert_close(res_row.cpu(), torch.tensor([[1.0, 5.0, 2.0, 6.0]], dtype=torch.float32))


def _worker_group_types_and_dtypes(rank, world_size, device_name):
    """Verify group forms, int64, single-element, and empty tensors."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([rank + 1], dtype=torch.int64, device=device)
    expected = torch.tensor([1, 2], dtype=torch.int64)

    out_name = funcol.all_gather_single(x, 0, dist.group.WORLD.group_name).wait()
    assert torch.equal(out_name.cpu(), expected)

    out_list = funcol.all_gather_single(x, 0, [0, 1], tag="", config=None).wait()
    assert torch.equal(out_list.cpu(), expected)

    mesh = init_device_mesh(device_name, (world_size,))
    out_mesh = funcol.all_gather_single(x, 0, mesh).wait()
    assert torch.equal(out_mesh.cpu(), expected)

    out_tuple = funcol.all_gather_single(x, 0, (mesh, 0)).wait()
    assert torch.equal(out_tuple.cpu(), expected)

    # Empty tensor along dim 0
    x_empty = torch.empty((0, 3), dtype=torch.float32, device=device)
    out_empty = funcol.all_gather_single(x_empty, 0, dist.group.WORLD).wait()
    assert out_empty.shape == (0, 3)


def _worker_invalid_group(rank, world_size, device_name):
    """Verify invalid group raises ValueError."""
    device = f"{device_name}:{rank}"
    x = torch.ones(2, dtype=torch.float32, device=device)
    raised = False
    try:
        funcol.all_gather_single(x, 0, 123)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError for invalid group"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFunctionalAllGatherSingle(TestCase):
    """Dual-NPU HCCL tests for torch.distributed.functional_collectives.all_gather_single."""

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
    def test_all_gather_single_dims_and_immutability(self):
        self._spawn_two_ranks(_worker_gather_dims_and_immutability)

    @skipIfUnsupportMultiNPU(2)
    def test_all_gather_single_group_types_and_dtypes(self):
        self._spawn_two_ranks(_worker_group_types_and_dtypes)

    @skipIfUnsupportMultiNPU(2)
    def test_all_gather_single_invalid_group(self):
        self._spawn_two_ranks(_worker_invalid_group)


if __name__ == "__main__":
    run_tests()
