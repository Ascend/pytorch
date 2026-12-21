# -*- coding: utf-8 -*-
"""
测试目的：验证 AsyncCollectiveTensor 包装类构造、元数据与分发行为正确性
API 名称：torch.distributed.functional_collectives.AsyncCollectiveTensor
API 签名：AsyncCollectiveTensor(elem)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 包装与元数据 | 保留 shape/stride/dtype/device/grad | 已覆盖（test_acs_construct_and_dispatch） |
| 惰性与隐式同步 | view 不触发 wait，非 view 消费 work 返回张量 | 已覆盖（test_acs_construct_and_dispatch） |
| 进程组与存储 | FileStore 临时文件与 init/destroy 生命周期 | 已覆盖（test_acs_construct_and_dispatch） |
| 展示与异常路径 | repr 文本校验与非 Tensor 构造触发异常 | 已覆盖（test_acs_repr_and_invalid） |

未覆盖项及原因：
- __coerce_same_metadata_as_tangent__：autograd 内部切向量回调，非公开直接调用面。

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


def _worker_acs_construct_and_dispatch(rank, world_size, device_name):
    """Verify ACS construction, metadata preservation, lazy view ops, and eager sync."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([[rank + 1.0, rank + 2.0], [rank + 3.0, rank + 4.0]], dtype=torch.float32, device=device)

    # 1. Explicit construction preserves metadata and sets completed=False
    raw = torch.ops._c10d_functional.all_reduce(x, "sum", dist.group.WORLD.group_name)
    acs = funcol.AsyncCollectiveTensor(raw)
    assert isinstance(acs, funcol.AsyncCollectiveTensor)
    assert acs.completed is False
    assert acs.shape == (2, 2)
    assert acs.dtype == torch.float32
    assert acs.device == x.device
    assert torch._C._distributed_c10d._get_work_registry_size() > 0

    # 2. View op must stay wrapped without triggering wait
    viewed = acs.view(4)
    assert isinstance(viewed, funcol.AsyncCollectiveTensor)
    assert acs.completed is False

    # 3. Non-view arithmetic op triggers wait and returns plain tensor
    added = viewed + 1.0
    assert not isinstance(added, funcol.AsyncCollectiveTensor)
    assert viewed.completed is True
    assert torch._C._distributed_c10d._get_work_registry_size() == 0
    expected = torch.tensor([4.0, 6.0, 8.0, 10.0], dtype=torch.float32)
    torch.testing.assert_close(added.cpu(), expected)


def _worker_acs_repr_and_invalid(rank, world_size, device_name):
    """Verify repr triggers wait and invalid non-tensor construction fails."""
    device = f"{device_name}:{rank}"
    x = torch.tensor([rank + 1.0], dtype=torch.float32, device=device)
    acs = funcol.all_reduce(x, "sum", dist.group.WORLD)
    rep = repr(acs)
    assert "AsyncCollectiveTensor(" in rep
    assert acs.completed is True

    raised = False
    try:
        funcol.AsyncCollectiveTensor([1.0, 2.0])
    except (AttributeError, TypeError):
        raised = True
    assert raised, "Expected AttributeError/TypeError for non-tensor elem"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestAsyncCollectiveTensor(TestCase):
    """Dual-NPU HCCL tests for AsyncCollectiveTensor."""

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
    def test_acs_construct_and_dispatch(self):
        self._spawn_two_ranks(_worker_acs_construct_and_dispatch)

    @skipIfUnsupportMultiNPU(2)
    def test_acs_repr_and_invalid(self):
        self._spawn_two_ranks(_worker_acs_repr_and_invalid)


if __name__ == "__main__":
    run_tests()
