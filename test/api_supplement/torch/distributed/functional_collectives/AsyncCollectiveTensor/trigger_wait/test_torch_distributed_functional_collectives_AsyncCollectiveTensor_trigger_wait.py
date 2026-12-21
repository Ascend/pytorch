# -*- coding: utf-8 -*-
"""
测试目的：验证 AsyncCollectiveTensor.trigger_wait 状态流转与同步语义正确性
API 名称：torch.distributed.functional_collectives.AsyncCollectiveTensor.trigger_wait
API 签名：AsyncCollectiveTensor.trigger_wait(self)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 首次与二次调用 | completed False->True 清零 work，二次直接返回 | 已覆盖（test_trigger_wait_state_transition） |
| 多原语与生命周期 | all_reduce/reduce_scatter_single 与 FileStore | 已覆盖（test_trigger_wait_state_transition） |
| 异常路径 | 传入多余位置参数触发 TypeError | 已覆盖（test_trigger_wait_invalid_args） |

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


def _worker_trigger_wait_state_transition(rank, world_size, device_name):
    """Verify first and subsequent trigger_wait calls toggle completed and return elem."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([rank + 2.0, rank + 6.0], dtype=torch.float32, device=device)

    acs = funcol.all_reduce(x, "sum", dist.group.WORLD)
    assert acs.completed is False
    assert torch._C._distributed_c10d._get_work_registry_size() > 0

    # First call: waits, clears registry, sets completed=True
    out1 = acs.trigger_wait()
    assert acs.completed is True
    assert not isinstance(out1, funcol.AsyncCollectiveTensor)
    assert torch._C._distributed_c10d._get_work_registry_size() == 0
    expected = torch.tensor([5.0, 13.0], dtype=torch.float32)
    torch.testing.assert_close(out1.cpu(), expected)

    # Second call: fast path returning self.elem directly
    out2 = acs.trigger_wait()
    assert acs.completed is True
    assert out2 is acs.elem
    torch.testing.assert_close(out2.cpu(), expected)

    # Verify with reduce_scatter_single as well
    rs_in = torch.tensor([rank + 1.0, rank + 10.0], dtype=torch.float32, device=device)
    rs_acs = funcol.reduce_scatter_single(rs_in, "sum", 0, dist.group.WORLD)
    assert rs_acs.completed is False
    rs_out = rs_acs.trigger_wait()
    assert rs_acs.completed is True
    exp_rs = torch.tensor([3.0] if rank == 0 else [21.0], dtype=torch.float32)
    torch.testing.assert_close(rs_out.cpu(), exp_rs)


def _worker_trigger_wait_invalid_args(rank, world_size, device_name):
    """Verify extra positional args to trigger_wait() raise TypeError."""
    device = f"{device_name}:{rank}"
    x = torch.ones(2, dtype=torch.float32, device=device)
    acs = funcol.all_reduce(x, "sum", dist.group.WORLD)
    raised = False
    try:
        acs.trigger_wait(1)
    except TypeError:
        raised = True
    assert raised, "Expected TypeError when passing extra argument to trigger_wait()"
    acs.trigger_wait()


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestAsyncCollectiveTensorTriggerWait(TestCase):
    """Dual-NPU HCCL tests for AsyncCollectiveTensor.trigger_wait."""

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
    def test_trigger_wait_state_transition(self):
        self._spawn_two_ranks(_worker_trigger_wait_state_transition)

    @skipIfUnsupportMultiNPU(2)
    def test_trigger_wait_invalid_args(self):
        self._spawn_two_ranks(_worker_trigger_wait_invalid_args)


if __name__ == "__main__":
    run_tests()
