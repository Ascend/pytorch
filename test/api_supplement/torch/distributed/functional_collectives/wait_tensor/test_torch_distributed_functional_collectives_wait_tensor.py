# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.functional_collectives.wait_tensor 接口功能正确性
API 名称：torch.distributed.functional_collectives.wait_tensor
API 签名：wait_tensor(tensor)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 多卡等待与幂等 | all_reduce/all_gather/reduce_scatter 及连续两次 | 已覆盖（test_wait_tensor_collectives_and_idempotency） |
| 大张量链式与普通 | (512, 512) 跨卡同步与普通张量原值返回 | 已覆盖（test_wait_tensor_large_chained_and_plain） |
| 进程组与存储 | FileStore 临时文件与 init/destroy 生命周期 | 已覆盖（全部用例统一管理） |
| 异常路径 | 非 Tensor（None/list）触发异常 | 已覆盖（test_wait_tensor_invalid_input） |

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


def _worker_wait_collectives_and_idempotency(rank, world_size, device_name):
    """Verify wait_tensor on async collective outputs and repeated idempotent waits."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([rank + 1.0, rank + 5.0], dtype=torch.float32, device=device)

    # 1. Wait on all_reduce AsyncCollectiveTensor and verify falsifiable unwrap + idempotency
    async_ar = funcol.all_reduce(x, "sum", dist.group.WORLD)
    assert isinstance(async_ar, funcol.AsyncCollectiveTensor), "Expected AsyncCollectiveTensor"
    waited_1 = funcol.wait_tensor(async_ar)
    assert not isinstance(waited_1, funcol.AsyncCollectiveTensor), "wait_tensor must unwrap ACS"
    expected_ar = torch.tensor([3.0, 11.0], dtype=torch.float32)
    torch.testing.assert_close(waited_1.cpu(), expected_ar)

    # Calling wait_tensor a second time on the same ACS must be idempotent
    waited_2 = funcol.wait_tensor(async_ar)
    assert not isinstance(waited_2, funcol.AsyncCollectiveTensor), "Second wait_tensor must unwrap ACS"
    torch.testing.assert_close(waited_2.cpu(), expected_ar)

    # 2. Wait on raw _c10d_functional op output
    group_name = dist.group.WORLD.group_name
    raw_ag = torch.ops._c10d_functional.all_gather_into_tensor(x, world_size, group_name)
    waited_ag = funcol.wait_tensor(raw_ag)
    expected_ag = torch.tensor([1.0, 5.0, 2.0, 6.0], dtype=torch.float32)
    torch.testing.assert_close(waited_ag.cpu(), expected_ag)

    # 3. Wait on reduce_scatter_single output
    rs_in = torch.tensor([[rank + 1.0], [rank + 10.0]], dtype=torch.float32, device=device)
    async_rs = funcol.reduce_scatter_single(rs_in, "sum", 0, dist.group.WORLD)
    waited_rs = funcol.wait_tensor(async_rs)
    expected_rs = torch.tensor([[3.0]] if rank == 0 else [[21.0]], dtype=torch.float32)
    torch.testing.assert_close(waited_rs.cpu(), expected_rs)


def _worker_large_chained_and_plain_tensor(rank, world_size, device_name):
    """Verify wait_tensor synchronizes large collective payload and handles plain tensors."""
    device = f"{device_name}:{rank}"
    large = torch.full((512, 512), float(rank + 1), dtype=torch.float32, device=device)
    waited = funcol.wait_tensor(funcol.all_reduce(large, "sum", dist.group.WORLD))
    # Immediately consume in downstream compute to confirm synchronization completed
    reduced_sum = (waited * 2.0).sum().item()
    expected_sum = 6.0 * 512 * 512
    assert abs(reduced_sum - expected_sum) < 1e-2, f"Expected {expected_sum}, got {reduced_sum}"

    # Plain tensor without pending collective work
    plain = torch.tensor([7.0, 8.0], dtype=torch.float32, device=device)
    plain_out = funcol.wait_tensor(plain)
    torch.testing.assert_close(plain_out.cpu(), torch.tensor([7.0, 8.0], dtype=torch.float32))


def _worker_invalid_input(rank, world_size, device_name):
    """Verify non-tensor inputs raise TypeError or RuntimeError."""
    for bad in (None, [1.0, 2.0]):
        raised = False
        try:
            funcol.wait_tensor(bad)
        except (TypeError, RuntimeError):
            raised = True
        assert raised, f"Expected TypeError/RuntimeError for input={bad!r}"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFunctionalWaitTensor(TestCase):
    """Dual-NPU HCCL tests for torch.distributed.functional_collectives.wait_tensor."""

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
    def test_wait_tensor_collectives_and_idempotency(self):
        self._spawn_two_ranks(_worker_wait_collectives_and_idempotency)

    @skipIfUnsupportMultiNPU(2)
    def test_wait_tensor_large_chained_and_plain(self):
        self._spawn_two_ranks(_worker_large_chained_and_plain_tensor)

    @skipIfUnsupportMultiNPU(2)
    def test_wait_tensor_invalid_input(self):
        self._spawn_two_ranks(_worker_invalid_input)


if __name__ == "__main__":
    run_tests()
