# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.functional_collectives.all_reduce_coalesced 接口功能正确性
API 名称：torch.distributed.functional_collectives.all_reduce_coalesced
API 签名：all_reduce_coalesced(self, reduceOp, group, tag="", *, config=None)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 批量归约与不可变 | sum/SUM/ReduceOp/avg/min/max 与原张量不变 | 已覆盖（test_all_reduce_coalesced_ops_and_immutability） |
| group 与多 dtype | 5 种 group 形态、多 dtype 与单张量列表 | 已覆盖（test_all_reduce_coalesced_groups_and_dtypes） |
| 进程组与存储 | FileStore 临时文件与 init/destroy 生命周期 | 已覆盖（全部用例统一管理） |
| 异常路径 | 非法 group（int/tuple）触发 ValueError | 已覆盖（test_all_reduce_coalesced_invalid_group） |

未覆盖项及原因：
- premul_sum / 自定义 config：config 为内部透传字典；本轮覆盖通用归约算法。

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


def _worker_all_reduce_coalesced_ops(rank, world_size, device_name):
    """Verify sum/SUM/ReduceOp/avg/min/max on multi-shape tensor list and immutability."""
    device = f"{device_name}:{rank}"
    t0 = torch.tensor([rank + 1.0, rank + 2.0], dtype=torch.float32, device=device)
    t1 = torch.tensor([[rank + 3.0], [rank + 4.0]], dtype=torch.float32, device=device)
    orig0, orig1 = t0.clone(), t1.clone()

    outs = funcol.all_reduce_coalesced([t0, t1], "sum", dist.group.WORLD)
    assert isinstance(outs, list) and len(outs) == 2
    assert all(isinstance(t, funcol.AsyncCollectiveTensor) for t in outs)
    waited = funcol.wait_tensors(outs)
    torch.testing.assert_close(waited[0].cpu(), torch.tensor([3.0, 5.0], dtype=torch.float32))
    torch.testing.assert_close(waited[1].cpu(), torch.tensor([[7.0], [9.0]], dtype=torch.float32))
    # Inputs must remain unmodified
    torch.testing.assert_close(t0.cpu(), orig0.cpu())
    torch.testing.assert_close(t1.cpu(), orig1.cpu())

    # Uppercase "SUM" and dist.ReduceOp.SUM
    outs_u = [t.wait() for t in funcol.all_reduce_coalesced([t0, t1], "SUM", dist.group.WORLD)]
    torch.testing.assert_close(outs_u[0].cpu(), torch.tensor([3.0, 5.0], dtype=torch.float32))

    outs_enum = [t.wait() for t in funcol.all_reduce_coalesced([t0, t1], dist.ReduceOp.SUM, dist.group.WORLD)]
    torch.testing.assert_close(outs_enum[1].cpu(), torch.tensor([[7.0], [9.0]], dtype=torch.float32))

    # avg / min / max
    outs_avg = [t.wait() for t in funcol.all_reduce_coalesced([t0, t1], "avg", dist.group.WORLD)]
    torch.testing.assert_close(outs_avg[0].cpu(), torch.tensor([1.5, 2.5], dtype=torch.float32))

    outs_min = [t.wait() for t in funcol.all_reduce_coalesced([t0, t1], "min", dist.group.WORLD)]
    torch.testing.assert_close(outs_min[0].cpu(), torch.tensor([1.0, 2.0], dtype=torch.float32))

    outs_max = [t.wait() for t in funcol.all_reduce_coalesced([t0, t1], "max", dist.group.WORLD)]
    torch.testing.assert_close(outs_max[1].cpu(), torch.tensor([[4.0], [5.0]], dtype=torch.float32))


def _worker_all_reduce_coalesced_groups_and_dtypes(rank, world_size, device_name):
    """Verify group forms, float16, int64, and single-tensor list."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([rank + 2.0], dtype=torch.float32, device=device)
    expected = torch.tensor([5.0], dtype=torch.float32)

    res_name = funcol.all_reduce_coalesced([x], "sum", dist.group.WORLD.group_name, tag="", config=None)[0].wait()
    torch.testing.assert_close(res_name.cpu(), expected)

    res_list = funcol.all_reduce_coalesced([x], "sum", [0, 1])[0].wait()
    torch.testing.assert_close(res_list.cpu(), expected)

    mesh = init_device_mesh(device_name, (world_size,))
    res_mesh = funcol.all_reduce_coalesced([x], "sum", mesh)[0].wait()
    torch.testing.assert_close(res_mesh.cpu(), expected)

    res_tuple = funcol.all_reduce_coalesced([x], "sum", (mesh, 0))[0].wait()
    torch.testing.assert_close(res_tuple.cpu(), expected)

    # float16 and int64 lists
    x_fp16 = torch.tensor([rank + 1.0, rank + 3.0], dtype=torch.float16, device=device)
    out_fp16 = funcol.all_reduce_coalesced([x_fp16], "sum", dist.group.WORLD)[0].wait()
    torch.testing.assert_close(out_fp16.cpu(), torch.tensor([3.0, 7.0], dtype=torch.float16))

    x_i64 = torch.tensor([rank + 10], dtype=torch.int64, device=device)
    out_i64 = funcol.all_reduce_coalesced([x_i64], "sum", dist.group.WORLD)[0].wait()
    assert torch.equal(out_i64.cpu(), torch.tensor([21], dtype=torch.int64))


def _worker_all_reduce_coalesced_invalid(rank, world_size, device_name):
    """Verify invalid group raises ValueError."""
    device = f"{device_name}:{rank}"
    x = torch.ones(2, dtype=torch.float32, device=device)
    for bad_group in (123, ("bad", "bad")):
        raised = False
        try:
            funcol.all_reduce_coalesced([x], "sum", bad_group)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for group={bad_group!r}"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFunctionalAllReduceCoalesced(TestCase):
    """Dual-NPU HCCL tests for torch.distributed.functional_collectives.all_reduce_coalesced."""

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
    def test_all_reduce_coalesced_ops_and_immutability(self):
        self._spawn_two_ranks(_worker_all_reduce_coalesced_ops)

    @skipIfUnsupportMultiNPU(2)
    def test_all_reduce_coalesced_groups_and_dtypes(self):
        self._spawn_two_ranks(_worker_all_reduce_coalesced_groups_and_dtypes)

    @skipIfUnsupportMultiNPU(2)
    def test_all_reduce_coalesced_invalid_group(self):
        self._spawn_two_ranks(_worker_all_reduce_coalesced_invalid)


if __name__ == "__main__":
    run_tests()
