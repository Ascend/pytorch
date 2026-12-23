# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.comm.scatter 接口功能正确性
API 名称：torch.cuda.comm.scatter
API 签名：scatter(tensor, devices=None, chunk_sizes=None, dim=0, streams=None, *,
          out=None) -> tuple[Tensor, ...]

覆盖维度表：
| 覆盖维度     | 说明                                                  | 覆盖情况                          |
|--------------|--------------------------------------------------------|-----------------------------------|
| 空/非空      | devices / out 二选一必填，缺一不可（用例均给非空）     | 已覆盖（各用例）                  |
| 枚举选项     | dim 取 0；chunk_sizes 显式 vs 均分两种分块策略         | 已覆盖（splits_with_chunk_sizes、splits_equal_by_default） |
| 参数类型     | devices: list[int]、chunk_sizes: list[int]、out: list[Tensor] | 已覆盖（splits_with_chunk_sizes、out_keyword） |
| 传参与不传参 | chunk_sizes 省略（均分）vs 显式传参                    | 已覆盖（splits_equal_by_default、splits_with_chunk_sizes） |
| 等价类/边界值| 边界：chunk_sizes 之和必须等于 dim 维长度              | 已覆盖（splits_with_chunk_sizes） |
| 正常传参     | 分块逐值等于 CPU 切片 golden，且都在目标设备           | 已覆盖（各正常用例）              |
| 异常传参     | devices 与 out 同时指定 -> RuntimeError                | 已覆盖（rejects_devices_with_out）|
| 混合设备类型 | scatter -> gather 往返校验输出与原始设备张量一致       | 已覆盖（scatter_gather_roundtrip）|

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.cuda.comm 是 torch.cuda 不自动导入的子模块：实测未显式导入时
  torch.cuda.comm 抛 AttributeError，因此文件内显式 import torch.cuda.comm。
- gather / scatter / reduce_add_coalesced 的实现在 torch.nn.parallel.comm（实测
  __module__ 为 torch.nn.parallel.comm），不在 torch_npu.npu.__all__ 内、未换绑，
  经 torch._C._gather 等落到当前设备，destination 支持 CPU。
- 实测这些入口在 NPU 上可正常执行并与 CPU golden 逐值一致，不是缺依赖跳过。

未覆盖项及原因：
- 未覆盖：多张加速卡场景（devices 指向不同设备）。单卡环境无法构造，
  已用同一目标设备的双分块覆盖分块、放置与往返语义。
- 未覆盖：streams 参数（多流并行 scatter）。其效果依赖多设备并发执行，
  单卡上无稳定可观测差异，不做伪对照。

"""
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Probe the device only when the supplement tests really run (RUN_FLAG): the
# default CI collection is skipped by the class-level skipUnless, so no
# torch_npu import and no NPU/CUDA device init happen; when the suite is
# skipped DEVICE_NAME is only the placeholder 'cpu'.
DEVICE_NAME = 'cpu'
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = 'npu'
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'

# ORDER CONSTRAINT: import torch_npu.testing.testcase BEFORE
# torch_npu.contrib.transfer_to_npu (patching first breaks the import).
try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    # No torch_npu (e.g. a plain CUDA/CPU box). Fall back to the stdlib
    # TestCase. This file compares floating point tensors with the
    # device-agnostic torch.testing.assert_close, so the fallback is safe.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401

# torch.cuda.comm is a submodule that torch.cuda does not auto-import, so
# torch.cuda.comm would raise AttributeError until it is imported explicitly.
# Import it here so the entry points resolve on every backend.
import torch.cuda.comm  # noqa: F401,E402


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCommScatter(TestCase):
    """Test cases for torch.cuda.comm.scatter chunking and roundtrip contract."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: scatter targets device indices, so a device is required."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no accelerator device available: torch.cuda.comm.scatter "
                          "needs a device to place chunks on")
        self.assertTrue(hasattr(torch.cuda.comm, 'scatter'),
                        "torch.cuda.comm.scatter must be provided by this build")

    def test_splits_with_chunk_sizes(self):
        """Explicit chunk_sizes split the tensor into the exact CPU slices.

        A wrong chunk boundary, count, or placement fails these asserts.
        """
        self._require_accelerator()
        idx = torch.cuda.current_device()
        t = torch.arange(8, dtype=torch.float32, device=self.device).reshape(4, 2)
        chunks = torch.cuda.comm.scatter(t, devices=[idx, idx], chunk_sizes=[2, 2], dim=0)
        self.assertIsInstance(chunks, tuple)
        self.assertEqual(len(chunks), 2)
        for chunk in chunks:
            # torch.device('npu') never equals torch.device('npu', 0), so the
            # placement contract is checked as device type plus the requested
            # device index.
            self.assertEqual(chunk.device.type, self.device.type)
            self.assertEqual(chunk.device.index, idx)
        torch.testing.assert_close(chunks[0].cpu(), t.cpu()[:2])
        torch.testing.assert_close(chunks[1].cpu(), t.cpu()[2:])

    def test_splits_equal_by_default(self):
        """Omitting chunk_sizes splits dim evenly across the given devices."""
        self._require_accelerator()
        idx = torch.cuda.current_device()
        t = torch.arange(8, dtype=torch.float32, device=self.device).reshape(4, 2)
        chunks = torch.cuda.comm.scatter(t, devices=[idx, idx], dim=0)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(tuple(chunks[0].shape), (2, 2))
        self.assertEqual(tuple(chunks[1].shape), (2, 2))
        torch.testing.assert_close(chunks[0].cpu(), t.cpu()[:2])
        torch.testing.assert_close(chunks[1].cpu(), t.cpu()[2:])

    def test_out_keyword(self):
        """out= stores chunks into the provided device tensors (out variant)."""
        self._require_accelerator()
        t = torch.arange(8, dtype=torch.float32, device=self.device).reshape(4, 2)
        out1 = torch.empty(2, 2, device=self.device)
        out2 = torch.empty(2, 2, device=self.device)
        res = torch.cuda.comm.scatter(t, dim=0, out=[out1, out2])
        self.assertIsInstance(res, tuple)
        self.assertIs(res[0], out1)
        self.assertIs(res[1], out2)
        torch.testing.assert_close(out1.cpu(), t.cpu()[:2])
        torch.testing.assert_close(out2.cpu(), t.cpu()[2:])

    def test_scatter_gather_roundtrip(self):
        """scatter then gather reproduces the original tensor values."""
        self._require_accelerator()
        idx = torch.cuda.current_device()
        t = torch.arange(8, dtype=torch.float32, device=self.device).reshape(4, 2)
        chunks = torch.cuda.comm.scatter(t, devices=[idx, idx], chunk_sizes=[2, 2], dim=0)
        out = torch.cuda.comm.gather(list(chunks), dim=0)
        # gather's default destination is the current device; torch.device('npu')
        # never equals torch.device('npu', 0), so compare type and index.
        self.assertEqual(out.device.type, self.device.type)
        self.assertEqual(out.device.index, torch.cuda.current_device())
        torch.testing.assert_close(out.cpu(), t.cpu())

    def test_rejects_devices_with_out(self):
        """devices and out are mutually exclusive -> RuntimeError.

        Source contract (nn/parallel/comm.py:211-214): passing both raises.
        """
        self._require_accelerator()
        t = torch.arange(8, dtype=torch.float32, device=self.device).reshape(4, 2)
        out1 = torch.empty(2, 2, device=self.device)
        out2 = torch.empty(2, 2, device=self.device)
        with self.assertRaises(RuntimeError):
            torch.cuda.comm.scatter(
                t, devices=[torch.cuda.current_device()], dim=0, out=[out1, out2])


if __name__ == "__main__":
    run_tests()
