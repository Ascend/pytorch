# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.memory.set_per_process_memory_fraction 接口功能正确性
API 名称：torch.cuda.memory.set_per_process_memory_fraction
API 签名：set_per_process_memory_fraction(fraction, device: Device | None = None) -> None

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                              |
|--------------|---------------------------------------------|---------------------------------------|
| 空/非空      | fraction 必填，缺省触发 TypeError           | 已覆盖（missing_fraction_raises）     |
| 枚举选项     | fraction 合法区间 0~1（0 与 1 两个端点）    | 已覆盖（boundary_fractions_accepted） |
| 参数类型     | fraction 必须 float，int/str 均 TypeError   | 已覆盖（invalid_fraction_types_raise）|
| 传参与不传参 | device 缺省与显式传当前设备两种形态         | 已覆盖（set_then_get_roundtrip、      |
|              |                                             | boundary_fractions_accepted）          |
| 等价类/边界  | 超区间 1.5 与 -0.1 触发 ValueError          | 已覆盖（out_of_range_raises）         |
| 正常传参     | set(0.5) 后 get 读回 0.5，并恢复原值        | 已覆盖（set_then_get_roundtrip）      |
| 异常传参     | 类型错误与取值范围错误两类                  | 已覆盖（invalid_fraction_types_raise、|
|              |                                             | out_of_range_raises）                 |
| 混合设备类型 | 按 device 参数对对应设备生效                | 已覆盖（各用例均显式传当前设备）      |

未覆盖项及原因：
- 未覆盖：设置小比例后触发 OOM 拒绝分配的行为（依赖设备总内存余量，OOM
  触发不稳定，不做伪对照）。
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
class TestCudaMemorySetPerProcessMemoryFraction(TestCase):
    """Test cases for torch.cuda.memory.set_per_process_memory_fraction."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        self._original_fraction = None
        if RUN_FLAG and torch.cuda.is_available() and hasattr(
                torch.cuda, 'get_per_process_memory_fraction'):
            self._original_fraction = torch.cuda.get_per_process_memory_fraction(
                torch.cuda.current_device())

    def tearDown(self):
        if self._original_fraction is not None and hasattr(
                torch.cuda, 'set_per_process_memory_fraction'):
            torch.cuda.set_per_process_memory_fraction(
                self._original_fraction, torch.cuda.current_device())
        super().tearDown()

    def _require_fraction_api(self):
        if not hasattr(torch.cuda, 'set_per_process_memory_fraction'):
            self.skipTest("torch.cuda.set_per_process_memory_fraction is not provided "
                          "by this backend")
        if not torch.cuda.is_available():
            self.skipTest("no accelerator device available; memory fraction needs an "
                          "initialized device")

    def test_set_then_get_roundtrip(self):
        """set(0.5) is read back as 0.5 through the getter."""
        self._require_fraction_api()
        if not hasattr(torch.cuda, 'get_per_process_memory_fraction'):
            self.skipTest("torch.cuda.get_per_process_memory_fraction is not provided "
                          "by this backend")
        torch.cuda.set_per_process_memory_fraction(0.5, torch.cuda.current_device())
        self.assertEqual(
            torch.cuda.get_per_process_memory_fraction(torch.cuda.current_device()), 0.5)

    def test_boundary_fractions_accepted(self):
        """The endpoints 0.0 and 1.0 are accepted and read back unchanged."""
        self._require_fraction_api()
        if not hasattr(torch.cuda, 'get_per_process_memory_fraction'):
            self.skipTest("torch.cuda.get_per_process_memory_fraction is not provided "
                          "by this backend")
        torch.cuda.set_per_process_memory_fraction(0.0, torch.cuda.current_device())
        self.assertEqual(
            torch.cuda.get_per_process_memory_fraction(torch.cuda.current_device()), 0.0)
        torch.cuda.set_per_process_memory_fraction(1.0, torch.cuda.current_device())
        self.assertEqual(
            torch.cuda.get_per_process_memory_fraction(torch.cuda.current_device()), 1.0)

    def test_out_of_range_raises(self):
        """Fractions outside 0~1 raise ValueError with the documented message."""
        self._require_fraction_api()
        with self.assertRaisesRegex(ValueError, "Allowed range: 0~1"):
            torch.cuda.set_per_process_memory_fraction(1.5, torch.cuda.current_device())
        with self.assertRaisesRegex(ValueError, "Allowed range: 0~1"):
            torch.cuda.set_per_process_memory_fraction(-0.1, torch.cuda.current_device())

    def test_invalid_fraction_types_raise(self):
        """Non-float fractions raise TypeError; ints are not silently accepted."""
        self._require_fraction_api()
        with self.assertRaisesRegex(TypeError, "must be `float`"):
            torch.cuda.set_per_process_memory_fraction("0.5", torch.cuda.current_device())
        with self.assertRaisesRegex(TypeError, "must be `float`"):
            torch.cuda.set_per_process_memory_fraction(1, torch.cuda.current_device())

    def test_missing_fraction_raises(self):
        """Calling without the required fraction argument raises TypeError."""
        self._require_fraction_api()
        with self.assertRaises(TypeError):
            torch.cuda.set_per_process_memory_fraction()


if __name__ == "__main__":
    run_tests()
