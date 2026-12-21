# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.functional_collectives.all_reduce 接口功能正确性
API 名称：torch.distributed.functional_collectives.all_reduce
API 签名：all_reduce(self, reduceOp, group, tag="", *, config=None)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 归约、异步与不可变 | sum/avg/min/max/product、显隐式同步与输入不变 | 已覆盖（test_all_reduce_ops_and_immutability） |
| group 类型 | PG/str/List[int]/DeviceMesh/(Mesh, 0) 共 5 种 | 已覆盖（test_all_reduce_group_types） |
| 边界与数据类型 | float32/float16/int64/单元素/空张量/非连续 | 已覆盖（test_all_reduce_boundary_dtypes_and_shapes） |
| 进程组与存储 | FileStore 临时文件与 init/destroy 生命周期 | 已覆盖（全部用例统一管理） |
| 异常路径 | 非法 group 类型与非法 tuple 触发 ValueError | 已覆盖（test_all_reduce_invalid_group） |

未覆盖项及原因：
- premul_sum / 自定义 config：config 为内部透传字典；docstring 提及的 List[List[int]] 在 _resolve_group 中实际不受支持（改测 str group_name）。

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


def _worker_reduce_ops_and_immutability(rank, world_size, device_name):
    """Verify sum/avg/min/max/ReduceOp, AsyncCollectiveTensor, and input immutability."""
    device = f"{device_name}:{rank}"
    base = torch.tensor([[rank + 1.0, (rank + 1.0) * 2.0]], dtype=torch.float32, device=device)
    original = base.clone()

    # String reduceOp variants and explicit wait()
    out_sum = funcol.all_reduce(base, "sum", dist.group.WORLD)
    assert isinstance(out_sum, funcol.AsyncCollectiveTensor), "Expected AsyncCollectiveTensor"
    res_sum = out_sum.wait()
    expected_sum = torch.tensor([[3.0, 6.0]], dtype=torch.float32)
    torch.testing.assert_close(res_sum.cpu(), expected_sum)
    # Functional collective must leave input unmodified
    torch.testing.assert_close(base.cpu(), original.cpu())

    # Uppercase string and implicit wait on downstream tensor op
    out_sum_upper = funcol.all_reduce(base, "SUM", dist.group.WORLD)
    torch.testing.assert_close((out_sum_upper + 1.0).cpu(), expected_sum + 1.0)

    # dist.ReduceOp enum input
    out_enum = funcol.all_reduce(base, dist.ReduceOp.SUM, dist.group.WORLD)
    torch.testing.assert_close(out_enum.wait().cpu(), expected_sum)

    # avg / min / max
    out_avg = funcol.all_reduce(base, "avg", dist.group.WORLD).wait()
    torch.testing.assert_close(out_avg.cpu(), torch.tensor([[1.5, 3.0]], dtype=torch.float32))

    out_min = funcol.all_reduce(base, "min", dist.group.WORLD).wait()
    torch.testing.assert_close(out_min.cpu(), torch.tensor([[1.0, 2.0]], dtype=torch.float32))

    out_max = funcol.all_reduce(base, "max", dist.group.WORLD).wait()
    torch.testing.assert_close(out_max.cpu(), torch.tensor([[2.0, 4.0]], dtype=torch.float32))

    out_prod = funcol.all_reduce(base, "product", dist.group.WORLD).wait()
    torch.testing.assert_close(out_prod.cpu(), torch.tensor([[2.0, 8.0]], dtype=torch.float32))


def _worker_group_types(rank, world_size, device_name):
    """Verify all supported group forms: PG, str group_name, List[int], DeviceMesh, (DeviceMesh, int)."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([float(rank + 2)], dtype=torch.float32, device=device)
    expected = torch.tensor([5.0], dtype=torch.float32)

    # 1. ProcessGroup with explicit tag=""
    out_pg = funcol.all_reduce(x, "sum", dist.group.WORLD, tag="", config=None).wait()
    torch.testing.assert_close(out_pg.cpu(), expected)

    # 2. List[int]
    out_list = funcol.all_reduce(x, "sum", [0, 1]).wait()
    torch.testing.assert_close(out_list.cpu(), expected)

    # 3. str (group_name)
    out_name = funcol.all_reduce(x, "sum", dist.group.WORLD.group_name).wait()
    torch.testing.assert_close(out_name.cpu(), expected)

    # 4. 1D DeviceMesh
    mesh = init_device_mesh(device_name, (world_size,))
    out_mesh = funcol.all_reduce(x, "sum", mesh).wait()
    torch.testing.assert_close(out_mesh.cpu(), expected)

    # 5. (DeviceMesh, dim) tuple
    out_mesh_tuple = funcol.all_reduce(x, "sum", (mesh, 0)).wait()
    torch.testing.assert_close(out_mesh_tuple.cpu(), expected)


def _worker_dtypes_and_edge_shapes(rank, world_size, device_name):
    """Verify float16, int64, single-element, empty, and non-contiguous tensors."""
    device = f"{device_name}:{rank}"

    # float16
    x_fp16 = torch.tensor([rank + 1.0, rank + 3.0], dtype=torch.float16, device=device)
    out_fp16 = funcol.all_reduce(x_fp16, "sum", dist.group.WORLD).wait()
    torch.testing.assert_close(out_fp16.cpu(), torch.tensor([3.0, 7.0], dtype=torch.float16))

    # int64
    x_i64 = torch.tensor([rank + 10, rank + 20], dtype=torch.int64, device=device)
    out_i64 = funcol.all_reduce(x_i64, "sum", dist.group.WORLD).wait()
    assert torch.equal(out_i64.cpu(), torch.tensor([21, 41], dtype=torch.int64))

    # Empty tensor
    x_empty = torch.empty((0, 3), dtype=torch.float32, device=device)
    out_empty = funcol.all_reduce(x_empty, "sum", dist.group.WORLD).wait()
    assert out_empty.shape == (0, 3)

    # Non-contiguous transposed tensor
    x_noncontig = (torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=device) * (rank + 1)).t()
    assert not x_noncontig.is_contiguous()
    out_nc = funcol.all_reduce(x_noncontig, "sum", dist.group.WORLD).wait()
    expected_nc = torch.tensor([[3.0, 9.0], [6.0, 12.0]], dtype=torch.float32)
    torch.testing.assert_close(out_nc.cpu(), expected_nc)


def _worker_invalid_arguments(rank, world_size, device_name):
    """Verify invalid group inputs raise ValueError."""
    device = f"{device_name}:{rank}"
    x = torch.ones(2, dtype=torch.float32, device=device)

    for bad_group in (123, ("bad", "bad"), (dist.group.WORLD, 0)):
        raised = False
        try:
            funcol.all_reduce(x, "sum", bad_group)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for group={bad_group!r}"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFunctionalAllReduce(TestCase):
    """Dual-NPU HCCL tests for torch.distributed.functional_collectives.all_reduce."""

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
    def test_all_reduce_ops_and_immutability(self):
        self._spawn_two_ranks(_worker_reduce_ops_and_immutability)

    @skipIfUnsupportMultiNPU(2)
    def test_all_reduce_group_types(self):
        self._spawn_two_ranks(_worker_group_types)

    @skipIfUnsupportMultiNPU(2)
    def test_all_reduce_boundary_dtypes_and_shapes(self):
        self._spawn_two_ranks(_worker_dtypes_and_edge_shapes)

    @skipIfUnsupportMultiNPU(2)
    def test_all_reduce_invalid_group(self):
        self._spawn_two_ranks(_worker_invalid_arguments)


if __name__ == "__main__":
    run_tests()
