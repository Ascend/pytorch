# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.functional_collectives.all_to_all_single 接口功能正确性
API 名称：torch.distributed.functional_collectives.all_to_all_single
API 签名：all_to_all_single(self, output_split_sizes, input_split_sizes, group, tag="", *, config=None)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 等分与非等分交换 | None/None 与显式 split、零分片及输入不可变性 | 已覆盖（test_all_to_all_single_equal_and_unequal） |
| group 与多 dtype | 5 种 group 形态、float32/int64 与 2D 张量 | 已覆盖（test_all_to_all_single_group_types_and_dtypes） |
| 进程组与存储 | FileStore 临时文件与 init/destroy 生命周期 | 已覆盖（全部用例统一管理） |
| 异常路径 | 单边 None/非 int split/非法 group 触发异常 | 已覆盖（test_all_to_all_single_invalid_inputs） |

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


def _worker_all_to_all_equal_and_unequal(rank, world_size, device_name):
    """Verify equal (None/None) and unequal explicit splits with immutability."""
    device = f"{device_name}:{rank}"

    # 1. Equal split with output_split_sizes=None, input_split_sizes=None
    if rank == 0:
        x_eq = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=device)
    else:
        x_eq = torch.tensor([[10.0, 20.0], [30.0, 40.0]], dtype=torch.float32, device=device)
    original = x_eq.clone()

    out_eq = funcol.all_to_all_single(x_eq, None, None, dist.group.WORLD)
    assert isinstance(out_eq, funcol.AsyncCollectiveTensor), "Expected AsyncCollectiveTensor"
    res_eq = out_eq.wait()
    expected_eq = torch.tensor(
        [[1.0, 2.0], [10.0, 20.0]] if rank == 0 else [[3.0, 4.0], [30.0, 40.0]],
        dtype=torch.float32,
    )
    torch.testing.assert_close(res_eq.cpu(), expected_eq)
    torch.testing.assert_close(x_eq.cpu(), original.cpu())

    # 2. Unequal explicit splits:
    # rank 0 sends [1, 2] rows; rank 1 sends [3, 1] rows
    if rank == 0:
        x_uneq = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float32, device=device)
        in_splits, out_splits = [1, 2], [1, 3]
        expected_uneq = torch.tensor([[1.0], [10.0], [11.0], [12.0]], dtype=torch.float32)
    else:
        x_uneq = torch.tensor([[10.0], [11.0], [12.0], [13.0]], dtype=torch.float32, device=device)
        in_splits, out_splits = [3, 1], [2, 1]
        expected_uneq = torch.tensor([[2.0], [3.0], [13.0]], dtype=torch.float32)

    res_uneq = funcol.all_to_all_single(x_uneq, out_splits, in_splits, dist.group.WORLD).wait()
    torch.testing.assert_close(res_uneq.cpu(), expected_uneq)


def _worker_all_to_all_group_types_and_dtypes(rank, world_size, device_name):
    """Verify group forms, int64 dtype, and zero-sized split."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([rank * 10 + 1, rank * 10 + 2], dtype=torch.int64, device=device)
    expected = torch.tensor([1, 11] if rank == 0 else [2, 12], dtype=torch.int64)

    out_name = funcol.all_to_all_single(x, None, None, dist.group.WORLD.group_name, tag="", config=None).wait()
    assert torch.equal(out_name.cpu(), expected)

    out_list = funcol.all_to_all_single(x, [1, 1], [1, 1], [0, 1]).wait()
    assert torch.equal(out_list.cpu(), expected)

    mesh = init_device_mesh(device_name, (world_size,))
    out_mesh = funcol.all_to_all_single(x, None, None, mesh).wait()
    assert torch.equal(out_mesh.cpu(), expected)

    out_tuple = funcol.all_to_all_single(x, None, None, (mesh, 0)).wait()
    assert torch.equal(out_tuple.cpu(), expected)

    # Zero-sized split: rank 0 sends all 2 elements to rank 1, rank 1 sends all 2 to rank 0
    in_zero = [0, 2] if rank == 0 else [2, 0]
    out_zero = [0, 2] if rank == 0 else [2, 0]
    res_zero = funcol.all_to_all_single(x, out_zero, in_zero, dist.group.WORLD).wait()
    expected_zero = torch.tensor([11, 12] if rank == 0 else [1, 2], dtype=torch.int64)
    assert torch.equal(res_zero.cpu(), expected_zero)


def _worker_all_to_all_invalid_inputs(rank, world_size, device_name):
    """Verify mismatched None splits, non-int split sizes, and invalid group raise errors."""
    device = f"{device_name}:{rank}"
    x = torch.ones(2, dtype=torch.float32, device=device)

    for out_s, in_s in (([1, 1], None), (None, [1, 1]), ([1.5, 0.5], [1, 1]), ([1, 1], [1.5, 0.5])):
        raised = False
        try:
            funcol.all_to_all_single(x, out_s, in_s, dist.group.WORLD)
        except AssertionError:
            raised = True
        assert raised, f"Expected AssertionError for splits ({out_s}, {in_s})"

    raised_val = False
    try:
        funcol.all_to_all_single(x, None, None, 123)
    except ValueError:
        raised_val = True
    assert raised_val, "Expected ValueError for invalid group"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFunctionalAllToAllSingle(TestCase):
    """Dual-NPU HCCL tests for torch.distributed.functional_collectives.all_to_all_single."""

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
    def test_all_to_all_single_equal_and_unequal(self):
        self._spawn_two_ranks(_worker_all_to_all_equal_and_unequal)

    @skipIfUnsupportMultiNPU(2)
    def test_all_to_all_single_group_types_and_dtypes(self):
        self._spawn_two_ranks(_worker_all_to_all_group_types_and_dtypes)

    @skipIfUnsupportMultiNPU(2)
    def test_all_to_all_single_invalid_inputs(self):
        self._spawn_two_ranks(_worker_all_to_all_invalid_inputs)


if __name__ == "__main__":
    run_tests()
