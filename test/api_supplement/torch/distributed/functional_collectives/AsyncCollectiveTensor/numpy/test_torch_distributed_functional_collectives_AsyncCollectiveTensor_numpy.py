# -*- coding: utf-8 -*-
"""
测试目的：验证 AsyncCollectiveTensor.numpy 接口功能与设备契约正确性
API 名称：torch.distributed.functional_collectives.AsyncCollectiveTensor.numpy
API 签名：AsyncCollectiveTensor.numpy(self)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 设备张量契约 | 加速器 ACS 直接 .numpy() 先 wait 再抛 TypeError | 已覆盖（test_acs_numpy_device_and_cpu） |
| CPU 包装返回 | CPU ACS 调用 .numpy() 返回精确 ndarray | 已覆盖（test_acs_numpy_device_and_cpu） |
| 进程组与存储 | FileStore 临时文件与 init/destroy 生命周期 | 已覆盖（test_acs_numpy_device_and_cpu） |
| 异常路径 | 加速器直接转 numpy 触发含 device 提示 TypeError | 已覆盖（test_acs_numpy_device_and_cpu） |

未覆盖项及原因：
- 加速器无拷贝直转 numpy：PyTorch 约定 NPU/CUDA 张量不可直接调用 .numpy()，需先 .cpu()。

注意：多卡用例在 NPU/CUDA 环境运行，通信结果以各 rank 的期望数值为 Golden；
     device_count < 2 时以 self.skipTest 归入「环境不具备」，不伪造对照。
"""
import os
import tempfile
import unittest

import numpy as np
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


def _worker_acs_numpy_device_and_cpu(rank, world_size, device_name):
    """Verify .numpy() waits and enforces device contract on NPU/CUDA, and succeeds on CPU ACS."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([rank + 1.0, rank + 3.0], dtype=torch.float32, device=device)

    # 1. On accelerator ACS: .numpy() calls self.wait().numpy() -> clears work then raises TypeError
    acs = funcol.all_reduce(x, "sum", dist.group.WORLD)
    assert torch._C._distributed_c10d._get_work_registry_size() > 0
    raised = False
    try:
        acs.numpy()
    except TypeError as exc:
        assert "device type tensor to numpy" in str(exc)
        raised = True
    assert raised, "Expected TypeError when calling .numpy() on accelerator ACS"
    assert torch._C._distributed_c10d._get_work_registry_size() == 0

    # 2. On CPU-wrapped ACS carrying reduced collective values: returns exact np.ndarray
    cpu_acs = funcol.AsyncCollectiveTensor(acs.wait().cpu())
    arr = cpu_acs.numpy()
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float32
    np.testing.assert_allclose(arr, np.array([3.0, 7.0], dtype=np.float32))

    # 3. int64 CPU ACS
    xi = torch.tensor([rank + 10, rank + 20], dtype=torch.int64, device=device)
    cpu_acs_i64 = funcol.AsyncCollectiveTensor(funcol.all_reduce(xi, "sum", dist.group.WORLD).wait().cpu())
    arr_i64 = cpu_acs_i64.numpy()
    assert isinstance(arr_i64, np.ndarray)
    assert arr_i64.dtype == np.int64
    np.testing.assert_array_equal(arr_i64, np.array([21, 41], dtype=np.int64))


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestAsyncCollectiveTensorNumpy(TestCase):
    """Dual-NPU HCCL tests for AsyncCollectiveTensor.numpy."""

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
    def test_acs_numpy_device_and_cpu(self):
        self._spawn_two_ranks(_worker_acs_numpy_device_and_cpu)


if __name__ == "__main__":
    run_tests()
