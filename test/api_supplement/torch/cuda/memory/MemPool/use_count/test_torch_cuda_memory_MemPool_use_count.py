# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.memory.MemPool.use_count 接口功能正确性
API 名称：torch.cuda.memory.MemPool.use_count
API 签名：use_count(self) -> int

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                              |
|--------------|---------------------------------------------|---------------------------------------|
| 空/非空      | 无空值语义；返回引用计数值                  | 不适用                                |
| 枚举选项     | 本接口无枚举入参                            | 不适用                                |
| 参数类型     | 返回值必须是 int                            | 已覆盖（use_count_tracks_reference）  |
| 传参与不传参 | 无参形态，仅默认调用                        | 已覆盖（各用例）                      |
| 等价类/边界  | 进入 use_mem_pool 时 +1、退出后还原基线     | 已覆盖（use_count_tracks_reference）  |
| 正常传参     | 基线值在前后保持不变（无泄漏）              | 已覆盖（use_count_tracks_reference）  |
| 异常传参 | 无入参校验；多余参数 TypeError；use_mem_pool 内异常后计数还原 | 已覆盖 |
| 混合设备类型 | 引用计数为分配器级标识，与设备类型无关      | 不适用                                |

未覆盖项及原因：
- 未覆盖：CUDAGraph capture retain 场景下计数保持（需真实图捕获流程，超出
  本 API 直接契约，由 torch.cuda.CUDAGraph 专项覆盖）。
"""
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# 仅在补充测试真正运行（RUN_FLAG）时才探测设备：默认 CI 收集会被类级
# skipUnless 跳过，此时不做 torch_npu 导入与 NPU/CUDA 设备初始化，避免
# 不必要的探测开销；被跳过时 DEVICE_NAME 仅为占位值 'cpu'。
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
    # TestCase. This file does not compare floating point tensors, so the
    # fallback is safe here.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCudaMemoryMemPoolUseCount(TestCase):
    """Test cases for torch.cuda.memory.MemPool.use_count."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_mem_pool(self):
        if not hasattr(torch.cuda, 'MemPool') or not hasattr(torch.cuda, 'use_mem_pool'):
            self.skipTest("torch.cuda.MemPool/use_mem_pool is not provided by this backend")
        if not torch.cuda.is_available():
            self.skipTest("no accelerator device available; MemPool needs an initialized "
                          "device allocator")

    def test_use_count_tracks_reference(self):
        """use_count() increments inside use_mem_pool and returns to its baseline."""
        self._require_mem_pool()
        pool = torch.cuda.MemPool()
        self.assertIsInstance(pool.use_count(), int)
        baseline = pool.use_count()
        with torch.cuda.use_mem_pool(pool):
            self.assertEqual(pool.use_count(), baseline + 1)
        self.assertEqual(pool.use_count(), baseline)

    def test_use_count_stable_without_use(self):
        """Repeated reads on an unused pool return the same count."""
        self._require_mem_pool()
        pool = torch.cuda.MemPool()
        first = pool.use_count()
        second = pool.use_count()
        self.assertEqual(first, second)

    def test_use_count_restored_after_exception_in_context(self):
        """An exception inside use_mem_pool must restore the previous pool:
        the use count returns to its baseline after the failed block."""
        self._require_mem_pool()
        pool = torch.cuda.MemPool()
        baseline = pool.use_count()
        with self.assertRaises(RuntimeError):
            with torch.cuda.use_mem_pool(pool):
                self.assertEqual(pool.use_count(), baseline + 1)
                raise RuntimeError("boom")
        self.assertEqual(pool.use_count(), baseline)

    def test_two_pools_track_counts_independently(self):
        """Using pool_a does not change pool_b's count."""
        self._require_mem_pool()
        pool_a = torch.cuda.MemPool()
        pool_b = torch.cuda.MemPool()
        base_a, base_b = pool_a.use_count(), pool_b.use_count()
        with torch.cuda.use_mem_pool(pool_a):
            self.assertEqual(pool_a.use_count(), base_a + 1)
            self.assertEqual(pool_b.use_count(), base_b)
        self.assertEqual(pool_b.use_count(), base_b)

    def test_use_count_rejects_arguments(self):
        """use_count() is zero-argument: extra args raise TypeError."""
        self._require_mem_pool()
        pool = torch.cuda.MemPool()
        with self.assertRaises(TypeError):
            pool.use_count(0)


if __name__ == "__main__":
    run_tests()
