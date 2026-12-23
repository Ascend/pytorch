# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cpu.device_count 接口功能正确性
API 名称：torch.cpu.device_count
API 签名：device_count() -> int
        （torch/cpu/__init__.py L224-L229；设备无关代码占位实现，恒返回 1）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义（返回标量 int）             | 不适用                             |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 无入参（无参函数），返回 int 类型      | 已覆盖（returns_one）              |
| 传参与不传参 | 无参形态，仅默认调用                   | 已覆盖（returns_one）              |
| 等价类/边界  | 重复调用结果恒定为同一常量             | 已覆盖（returns_one）              |
| 正常传参 | 恒返回 1；与 current_device 'cpu' 联动；CPU 计算后不变 | 已覆盖 |
| 异常传参 | 无入参不触发校验；多余位置参数触发 TypeError | 已覆盖 |
| 混合设备类型 | 本接口为 CPU 设备无关占位契约          | 不适用                             |

未覆盖项及原因：
- 无（本接口为常量返回契约，可稳定断言项已全部落在上述用例）。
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
class TestCpuDeviceCount(TestCase):
    """Test cases for torch.cpu.device_count (device-agnostic placeholder)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_returns_one(self):
        """device_count() always returns the int 1, on repeated calls."""
        # Documented constant contract (torch/cpu/__init__.py L224-L229);
        # no accelerator device is required for this CPU-side API.
        count = torch.cpu.device_count()
        self.assertIsInstance(count, int)
        self.assertNotIsInstance(count, bool)
        self.assertEqual(count, 1)
        self.assertEqual(torch.cpu.device_count(), count)

    def test_consistent_with_current_device(self):
        """The single placeholder device: current_device() names it as the
        string 'cpu' (observed contract of the CPU placeholder)."""
        self.assertEqual(torch.cpu.device_count(), 1)
        self.assertEqual(torch.cpu.current_device(), "cpu")

    def test_constant_after_cpu_tensor_work(self):
        """CPU tensor work does not change the placeholder count."""
        _ = torch.randn(4) * 2.0
        self.assertEqual(torch.cpu.device_count(), 1)

    def test_extra_arguments_rejected(self):
        """device_count() is zero-argument: extra args raise TypeError."""
        with self.assertRaises(TypeError):
            torch.cpu.device_count(1)

    def test_stable_across_many_calls(self):
        """100 repeated calls return the identical constant."""
        counts = {torch.cpu.device_count() for _ in range(100)}
        self.assertEqual(counts, {1})


if __name__ == "__main__":
    run_tests()
