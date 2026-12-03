# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.memory.reset_accumulated_memory_stats 接口功能正确性
API 名称：torch.cuda.memory.reset_accumulated_memory_stats
API 签名：reset_accumulated_memory_stats(device: Device | None = None) -> None

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                              |
|--------------|---------------------------------------------|---------------------------------------|
| 空/非空      | 无空值语义；重置后累计计数归零              | 已覆盖（reset_zeroes_accumulated）    |
| 枚举选项     | 本接口无枚举入参                            | 不适用                                |
| 参数类型     | device 可传设备/int，返回 None              | 已覆盖（reset_zeroes_accumulated）    |
| 传参与不传参 | device 缺省落到当前设备（不传参用例）+      | 已覆盖（reset_zeroes_accumulated 不   |
|              | 显式传参形态                                | 传参；其余用例显式传 current_device） |
| 等价类/边界  | 重置只清累计，current 不变                  | 已覆盖（reset_keeps_current）         |
| 正常传参     | 重置后再分配，累计计数重新增长              | 已覆盖（reset_then_alloc_regrows）    |
| 异常传参     | 无异常路径（device 归一化由底层处理）       | 不适用                                |
| 混合设备类型 | 按 device 参数重置对应设备统计              | 不适用（单设备环境仅覆盖缺省形态）    |

未覆盖项及原因：
- 未覆盖：多卡环境下按 device 参数独立重置各卡累计统计（需要多卡环境）。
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
class TestCudaMemoryResetAccumulatedMemoryStats(TestCase):
    """Test cases for torch.cuda.memory.reset_accumulated_memory_stats."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_reset(self):
        if not hasattr(torch.cuda, 'reset_accumulated_memory_stats'):
            self.skipTest("torch.cuda.reset_accumulated_memory_stats is not provided "
                          "by this backend")
        if not torch.cuda.is_available():
            self.skipTest("no accelerator device available; device memory stats need an "
                          "initialized device")

    def _warm_up_allocator(self):
        """Serve one small device allocation before querying stats.

        Platform-behavior alignment: stock CUDA builds answer memory_stats
        with an empty dict until the caching allocator has served its first
        device allocation (the stats call itself does not trigger lazy
        device init), while the NPU adapter answers with a fully populated
        structure unconditionally. Warming up first puts both platforms in
        the same initialized-allocator state.
        """
        if self.device_name != 'cpu':
            torch.zeros(8, dtype=torch.uint8, device=self.device_name)

    def test_reset_zeroes_accumulated(self):
        """After the reset (device omitted -> current device), counters are zero."""
        self._require_reset()
        self._warm_up_allocator()
        torch.cuda.reset_accumulated_memory_stats()
        stats = torch.cuda.memory_stats(device=self.device_name)
        self.assertEqual(stats['allocation.all.allocated'], 0)
        self.assertEqual(stats['allocated_bytes.all.allocated'], 0)
        self.assertEqual(stats['num_ooms'], 0)

    def test_reset_keeps_current(self):
        """The reset must not change the 'current' counters."""
        self._require_reset()
        self._warm_up_allocator()
        before = torch.cuda.memory_stats(device=self.device_name)
        torch.cuda.reset_accumulated_memory_stats(torch.cuda.current_device())
        after = torch.cuda.memory_stats(device=self.device_name)
        self.assertEqual(before['allocated_bytes.all.current'],
                         after['allocated_bytes.all.current'])

    def test_reset_then_alloc_regrows(self):
        """A device allocation after the reset regrows the accumulated counters."""
        self._require_reset()
        self._warm_up_allocator()
        torch.cuda.reset_accumulated_memory_stats(torch.cuda.current_device())
        tensor = torch.zeros(8192, dtype=torch.uint8, device=self.device_name)
        stats = torch.cuda.memory_stats(device=self.device_name)
        self.assertGreaterEqual(stats['allocated_bytes.all.allocated'], 8192)


if __name__ == "__main__":
    run_tests()
