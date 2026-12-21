# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.functional_collectives.broadcast 接口功能正确性
API 名称：torch.distributed.functional_collectives.broadcast
API 签名：broadcast(self, src, group, tag="")

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 多卡广播与不可变 | src=0/src=1 广播、显隐式同步与输入不变校验 | 已覆盖（test_broadcast_src_and_immutability） |
| group 与边界 dtype | 5 种 group、多 dtype、空张量与非连续输入 | 已覆盖（test_broadcast_group_types_and_dtypes） |
| 进程组与存储 | FileStore 临时文件与 init/destroy 生命周期 | 已覆盖（全部用例统一管理） |
| 异常路径 | 非法 group（int/tuple）触发 ValueError | 已覆盖（test_broadcast_invalid_group） |

未覆盖项及原因：
- 非空 tag：ranks+tag 组合在上游已标记 FutureWarning 弃用，本轮覆盖默认 tag=""。

注意：多卡用例在 NPU/CUDA 环境运行，通信结果以源 rank 的期望数值为 Golden；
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


def _worker_broadcast_src_and_immutability(rank, world_size, device_name):
    """Verify broadcast from src=0 and src=1, AsyncCollectiveTensor, and immutability."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([[rank * 10.0 + 1.0, rank * 10.0 + 2.0]], dtype=torch.float32, device=device)
    original = x.clone()

    # Broadcast from src=0
    out0 = funcol.broadcast(x, src=0, group=dist.group.WORLD)
    assert isinstance(out0, funcol.AsyncCollectiveTensor), "Expected AsyncCollectiveTensor"
    res0 = out0.wait()
    torch.testing.assert_close(res0.cpu(), torch.tensor([[1.0, 2.0]], dtype=torch.float32))
    # Functional broadcast must leave non-src input tensor untouched
    torch.testing.assert_close(x.cpu(), original.cpu())

    # Broadcast from src=1 and verify implicit wait via arithmetic op
    out1 = funcol.broadcast(x, src=1, group=dist.group.WORLD)
    torch.testing.assert_close((out1 + 1.0).cpu(), torch.tensor([[12.0, 13.0]], dtype=torch.float32))
    torch.testing.assert_close(x.cpu(), original.cpu())


def _worker_broadcast_group_types_and_dtypes(rank, world_size, device_name):
    """Verify group forms, float16, int64, empty, and non-contiguous tensors."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([rank + 5.0, rank + 9.0], dtype=torch.float32, device=device)
    expected = torch.tensor([6.0, 10.0], dtype=torch.float32)

    out_name = funcol.broadcast(x, 1, dist.group.WORLD.group_name, tag="").wait()
    torch.testing.assert_close(out_name.cpu(), expected)

    out_list = funcol.broadcast(x, 1, [0, 1]).wait()
    torch.testing.assert_close(out_list.cpu(), expected)

    mesh = init_device_mesh(device_name, (world_size,))
    out_mesh = funcol.broadcast(x, 1, mesh).wait()
    torch.testing.assert_close(out_mesh.cpu(), expected)

    out_tuple = funcol.broadcast(x, 1, (mesh, 0)).wait()
    torch.testing.assert_close(out_tuple.cpu(), expected)

    # float16
    x_fp16 = torch.tensor([rank + 1.5], dtype=torch.float16, device=device)
    out_fp16 = funcol.broadcast(x_fp16, 0, dist.group.WORLD).wait()
    torch.testing.assert_close(out_fp16.cpu(), torch.tensor([1.5], dtype=torch.float16))

    # int64
    x_i64 = torch.tensor([rank + 100, rank + 200], dtype=torch.int64, device=device)
    out_i64 = funcol.broadcast(x_i64, 1, dist.group.WORLD).wait()
    assert torch.equal(out_i64.cpu(), torch.tensor([101, 201], dtype=torch.int64))

    # Empty tensor
    x_empty = torch.empty((0, 3), dtype=torch.float32, device=device)
    out_empty = funcol.broadcast(x_empty, 0, dist.group.WORLD).wait()
    assert out_empty.shape == (0, 3)

    # Non-contiguous tensor
    x_nc = (torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=device) + rank * 10.0).t()
    assert not x_nc.is_contiguous()
    out_nc = funcol.broadcast(x_nc, 1, dist.group.WORLD).wait()
    expected_nc = torch.tensor([[11.0, 13.0], [12.0, 14.0]], dtype=torch.float32)
    torch.testing.assert_close(out_nc.cpu(), expected_nc)


def _worker_broadcast_invalid_group(rank, world_size, device_name):
    """Verify invalid group inputs raise ValueError."""
    device = f"{device_name}:{rank}"
    x = torch.ones(2, dtype=torch.float32, device=device)
    for bad_group in (123, ("bad", "bad")):
        raised = False
        try:
            funcol.broadcast(x, 0, bad_group)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for group={bad_group!r}"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFunctionalBroadcast(TestCase):
    """Dual-NPU HCCL tests for torch.distributed.functional_collectives.broadcast."""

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
    def test_broadcast_src_and_immutability(self):
        self._spawn_two_ranks(_worker_broadcast_src_and_immutability)

    @skipIfUnsupportMultiNPU(2)
    def test_broadcast_group_types_and_dtypes(self):
        self._spawn_two_ranks(_worker_broadcast_group_types_and_dtypes)

    @skipIfUnsupportMultiNPU(2)
    def test_broadcast_invalid_group(self):
        self._spawn_two_ranks(_worker_broadcast_invalid_group)


if __name__ == "__main__":
    run_tests()
