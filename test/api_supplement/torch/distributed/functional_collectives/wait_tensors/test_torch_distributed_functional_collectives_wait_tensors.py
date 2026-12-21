# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.functional_collectives.wait_tensors 接口功能正确性
API 名称：torch.distributed.functional_collectives.wait_tensors
API 签名：wait_tensors(tensors)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 批量等待与幂等 | 批量集合通信解包为普通 Tensor 且二次调用幂等 | 已覆盖（test_wait_tensors_coalesced_and_idempotency） |
| 普通张量与空列表 | 普通张量列表原值返回，空列表触发 RuntimeError | 已覆盖（test_wait_tensors_plain_and_empty） |
| 进程组与存储 | FileStore 临时文件与 init/destroy 生命周期 | 已覆盖（全部用例统一管理） |
| 异常路径 | None 或含非 Tensor 元素触发异常 | 已覆盖（test_wait_tensors_invalid） |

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


def _worker_wait_tensors_coalesced_and_idempotency(rank, world_size, device_name):
    """Verify wait_tensors unwraps ACS lists, checks values, and is idempotent."""
    device = f"{device_name}:{rank}"
    t0 = torch.tensor([rank + 1.0, rank + 2.0], dtype=torch.float32, device=device)
    t1 = torch.tensor([rank + 5.0], dtype=torch.float32, device=device)

    # 1. all_reduce_coalesced + falsifiable unwrap + second wait on same ACS list
    async_ar = funcol.all_reduce_coalesced([t0, t1], "sum", dist.group.WORLD)
    assert all(isinstance(t, funcol.AsyncCollectiveTensor) for t in async_ar)
    waited_1 = funcol.wait_tensors(async_ar)
    assert len(waited_1) == 2
    assert all(not isinstance(t, funcol.AsyncCollectiveTensor) for t in waited_1)
    torch.testing.assert_close(waited_1[0].cpu(), torch.tensor([3.0, 5.0], dtype=torch.float32))
    torch.testing.assert_close(waited_1[1].cpu(), torch.tensor([11.0], dtype=torch.float32))

    waited_2 = funcol.wait_tensors(async_ar)
    assert all(not isinstance(t, funcol.AsyncCollectiveTensor) for t in waited_2)
    torch.testing.assert_close(waited_2[0].cpu(), torch.tensor([3.0, 5.0], dtype=torch.float32))

    # 2. all_gather_single_coalesced
    async_ag = funcol.all_gather_single_coalesced([t0, t1], dist.group.WORLD)
    waited_ag = funcol.wait_tensors(async_ag)
    assert all(not isinstance(t, funcol.AsyncCollectiveTensor) for t in waited_ag)
    torch.testing.assert_close(waited_ag[0].cpu(), torch.tensor([1.0, 2.0, 2.0, 3.0], dtype=torch.float32))
    torch.testing.assert_close(waited_ag[1].cpu(), torch.tensor([5.0, 6.0], dtype=torch.float32))

    # 3. reduce_scatter_single_coalesced
    rs_t = torch.tensor([rank + 1.0, rank + 10.0], dtype=torch.float32, device=device)
    async_rs = funcol.reduce_scatter_single_coalesced([rs_t], "sum", [0], dist.group.WORLD)
    waited_rs = funcol.wait_tensors(async_rs)
    assert all(not isinstance(t, funcol.AsyncCollectiveTensor) for t in waited_rs)
    exp_rs = torch.tensor([3.0] if rank == 0 else [21.0], dtype=torch.float32)
    torch.testing.assert_close(waited_rs[0].cpu(), exp_rs)

    # 4. Raw _c10d_functional coalesced output: verify work registry drops to 0 on wait_tensors
    group_name = dist.group.WORLD.group_name
    raw_ar = torch.ops._c10d_functional.all_reduce_coalesced([t0, t1], "sum", group_name)
    assert torch._C._distributed_c10d._get_work_registry_size() > 0, "Expected pending work before wait_tensors"
    waited_raw = funcol.wait_tensors(raw_ar)
    assert torch._C._distributed_c10d._get_work_registry_size() == 0, "Work registry not cleared"
    torch.testing.assert_close(waited_raw[0].cpu(), torch.tensor([3.0, 5.0], dtype=torch.float32))
    torch.testing.assert_close(waited_raw[1].cpu(), torch.tensor([11.0], dtype=torch.float32))


def _worker_wait_tensors_plain_and_empty(rank, world_size, device_name):
    """Verify wait_tensors handles plain tensors and empty list."""
    device = f"{device_name}:{rank}"
    p0 = torch.tensor([4.0, 5.0], dtype=torch.float32, device=device)
    p1 = torch.tensor([6.0], dtype=torch.float32, device=device)
    out_plain = funcol.wait_tensors([p0, p1])
    assert len(out_plain) == 2
    torch.testing.assert_close(out_plain[0].cpu(), torch.tensor([4.0, 5.0], dtype=torch.float32))
    torch.testing.assert_close(out_plain[1].cpu(), torch.tensor([6.0], dtype=torch.float32))

    # Empty list is rejected by _c10d_functional.wait_tensors with RuntimeError
    raised_empty = False
    try:
        funcol.wait_tensors([])
    except RuntimeError as exc:
        assert "at least one tensor" in str(exc)
        raised_empty = True
    assert raised_empty, "Expected RuntimeError for empty tensor list"


def _worker_wait_tensors_invalid(rank, world_size, device_name):
    """Verify invalid inputs raise TypeError or RuntimeError."""
    for bad in (None, [123]):
        raised = False
        try:
            funcol.wait_tensors(bad)
        except (TypeError, RuntimeError):
            raised = True
        assert raised, f"Expected TypeError/RuntimeError for input={bad!r}"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFunctionalWaitTensors(TestCase):
    """Dual-NPU HCCL tests for torch.distributed.functional_collectives.wait_tensors."""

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
    def test_wait_tensors_coalesced_and_idempotency(self):
        self._spawn_two_ranks(_worker_wait_tensors_coalesced_and_idempotency)

    @skipIfUnsupportMultiNPU(2)
    def test_wait_tensors_plain_and_empty(self):
        self._spawn_two_ranks(_worker_wait_tensors_plain_and_empty)

    @skipIfUnsupportMultiNPU(2)
    def test_wait_tensors_invalid(self):
        self._spawn_two_ranks(_worker_wait_tensors_invalid)


if __name__ == "__main__":
    run_tests()
