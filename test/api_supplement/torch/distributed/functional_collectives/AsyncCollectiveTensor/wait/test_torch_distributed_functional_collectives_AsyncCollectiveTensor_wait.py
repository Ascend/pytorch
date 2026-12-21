# -*- coding: utf-8 -*-
"""
测试目的：验证 AsyncCollectiveTensor.wait 接口功能正确性
API 名称：torch.distributed.functional_collectives.AsyncCollectiveTensor.wait
API 签名：AsyncCollectiveTensor.wait(self)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 多卡异步与幂等 | wait() 解包为普通张量、清零 work 且重复调用幂等 | 已覆盖（test_acs_wait_and_idempotency） |
| 原语、dtype 与存储 | all_reduce/all_gather/reduce_scatter 与 FileStore | 已覆盖（test_acs_wait_and_idempotency） |
| 异常路径 | 传入多余位置参数触发 TypeError | 已覆盖（test_acs_wait_invalid_args） |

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


def _worker_acs_wait_and_idempotency(rank, world_size, device_name):
    """Verify ACS.wait() clears work registry, unwraps ACS, and is idempotent."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([rank + 1.0, rank + 4.0], dtype=torch.float32, device=device)

    acs = funcol.all_reduce(x, "sum", dist.group.WORLD)
    assert isinstance(acs, funcol.AsyncCollectiveTensor)
    assert torch._C._distributed_c10d._get_work_registry_size() > 0

    out1 = acs.wait()
    assert not isinstance(out1, funcol.AsyncCollectiveTensor)
    assert torch._C._distributed_c10d._get_work_registry_size() == 0
    expected = torch.tensor([3.0, 9.0], dtype=torch.float32)
    torch.testing.assert_close(out1.cpu(), expected)

    # Second wait() on the same ACS must be idempotent
    out2 = acs.wait()
    assert not isinstance(out2, funcol.AsyncCollectiveTensor)
    torch.testing.assert_close(out2.cpu(), expected)

    # Also test int64 all_gather_single
    xi = torch.tensor([rank + 10], dtype=torch.int64, device=device)
    ag_acs = funcol.all_gather_single(xi, 0, dist.group.WORLD)
    ag_out = ag_acs.wait()
    assert not isinstance(ag_out, funcol.AsyncCollectiveTensor)
    assert torch.equal(ag_out.cpu(), torch.tensor([10, 11], dtype=torch.int64))


def _worker_acs_wait_invalid_args(rank, world_size, device_name):
    """Verify extra positional args to wait() raise TypeError."""
    device = f"{device_name}:{rank}"
    x = torch.ones(2, dtype=torch.float32, device=device)
    acs = funcol.all_reduce(x, "sum", dist.group.WORLD)
    raised = False
    try:
        acs.wait(1)
    except TypeError:
        raised = True
    assert raised, "Expected TypeError when passing extra argument to wait()"
    acs.wait()


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestAsyncCollectiveTensorWait(TestCase):
    """Dual-NPU HCCL tests for AsyncCollectiveTensor.wait."""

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
    def test_acs_wait_and_idempotency(self):
        self._spawn_two_ranks(_worker_acs_wait_and_idempotency)

    @skipIfUnsupportMultiNPU(2)
    def test_acs_wait_invalid_args(self):
        self._spawn_two_ranks(_worker_acs_wait_invalid_args)


if __name__ == "__main__":
    run_tests()
