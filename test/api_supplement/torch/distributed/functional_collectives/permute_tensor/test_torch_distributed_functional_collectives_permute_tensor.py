# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.functional_collectives.permute_tensor 接口功能正确性
API 名称：torch.distributed.functional_collectives.permute_tensor
API 签名：permute_tensor(self, src_dst, group, tag="")

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 多卡重排与不可变 | 交换 [1, 0] 与恒等 [0, 1] 排列及输入不变 | 已覆盖（test_permute_tensor_swap_and_identity） |
| group 与边界 dtype | 4 种 group 形态、float32/int64 与单元素边界 | 已覆盖（test_permute_tensor_group_types_and_dtypes） |
| 进程组与存储 | FileStore 临时文件与 init/destroy 生命周期 | 已覆盖（全部用例统一管理） |
| 异常路径 | 非法 group（int/str）触发 ValueError | 已覆盖（test_permute_tensor_invalid_group） |

未覆盖项及原因：
- 非空 tag：ranks+tag 组合在上游已标记 FutureWarning 弃用，本轮覆盖默认 tag=""。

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


def _worker_permute_swap_and_identity(rank, world_size, device_name):
    """Verify swap [1, 0] and identity [0, 1] permutations with immutability."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([rank * 10.0 + 1.0, rank * 10.0 + 2.0, rank * 10.0 + 3.0], dtype=torch.float32, device=device)
    original = x.clone()

    # Swap: rank 0 -> rank 1, rank 1 -> rank 0
    out_swap = funcol.permute_tensor(x, [1, 0], dist.group.WORLD)
    assert isinstance(out_swap, funcol.AsyncCollectiveTensor), "Expected AsyncCollectiveTensor"
    res_swap = out_swap.wait()
    peer = 1 - rank
    expected_swap = torch.tensor([peer * 10.0 + 1.0, peer * 10.0 + 2.0, peer * 10.0 + 3.0], dtype=torch.float32)
    torch.testing.assert_close(res_swap.cpu(), expected_swap)
    torch.testing.assert_close(x.cpu(), original.cpu())

    # Identity: rank 0 -> rank 0, rank 1 -> rank 1
    res_id = funcol.permute_tensor(x, [0, 1], dist.group.WORLD).wait()
    torch.testing.assert_close(res_id.cpu(), original.cpu())


def _worker_permute_group_types_and_dtypes(rank, world_size, device_name):
    """Verify group forms, int64, and single-element 1D tensor."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([rank + 7], dtype=torch.int64, device=device)
    expected = torch.tensor([(1 - rank) + 7], dtype=torch.int64)

    out_list = funcol.permute_tensor(x, [1, 0], [0, 1], tag="").wait()
    assert torch.equal(out_list.cpu(), expected)

    mesh = init_device_mesh(device_name, (world_size,))
    out_mesh = funcol.permute_tensor(x, [1, 0], mesh).wait()
    assert torch.equal(out_mesh.cpu(), expected)

    out_tuple = funcol.permute_tensor(x, [1, 0], (mesh, 0)).wait()
    assert torch.equal(out_tuple.cpu(), expected)


def _worker_permute_invalid_group(rank, world_size, device_name):
    """Verify invalid group inputs raise ValueError in _expand_group."""
    device = f"{device_name}:{rank}"
    x = torch.ones(2, dtype=torch.float32, device=device)
    for bad_group in (123, "invalid_str_group"):
        raised = False
        try:
            funcol.permute_tensor(x, [1, 0], bad_group)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for group={bad_group!r}"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFunctionalPermuteTensor(TestCase):
    """Dual-NPU HCCL tests for torch.distributed.functional_collectives.permute_tensor."""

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
    def test_permute_tensor_swap_and_identity(self):
        self._spawn_two_ranks(_worker_permute_swap_and_identity)

    @skipIfUnsupportMultiNPU(2)
    def test_permute_tensor_group_types_and_dtypes(self):
        self._spawn_two_ranks(_worker_permute_group_types_and_dtypes)

    @skipIfUnsupportMultiNPU(2)
    def test_permute_tensor_invalid_group(self):
        self._spawn_two_ranks(_worker_permute_invalid_group)


if __name__ == "__main__":
    run_tests()
