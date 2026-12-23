# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cpu.current_device 接口功能正确性
API 名称：torch.cpu.current_device
API 签名：current_device() -> str
        （torch/cpu/__init__.py L239-L244；设备无关代码占位实现，恒返回
        字符串 'cpu'）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 返回非空字符串                         | 已覆盖（returns_cpu_string）       |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 无入参（METH 级无参函数）              | 不适用                             |
| 传参与不传参 | 无参形态，仅默认调用                   | 已覆盖（returns_cpu_string）       |
| 等价类/边界  | set_device 前后返回值恒定              | 已覆盖（stable_across_set_device） |
| 正常传参     | 恒返回 'cpu' 字符串                    | 已覆盖（returns_cpu_string）       |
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
class TestCpuCurrentDevice(TestCase):
    """Test cases for torch.cpu.current_device (device-agnostic placeholder)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_returns_cpu_string(self):
        """current_device() always returns the string 'cpu'."""
        # Documented constant contract (torch/cpu/__init__.py L239-L244);
        # no accelerator device is required for this CPU-side API.
        ret = torch.cpu.current_device()
        self.assertIsInstance(ret, str)
        self.assertEqual(ret, "cpu")

    def test_stable_across_set_device(self):
        """The returned value stays 'cpu' across a no-op set_device call."""
        torch.cpu.set_device(torch.device('cpu'))
        self.assertEqual(torch.cpu.current_device(), "cpu")

    def test_returns_str_not_device_object(self):
        """The return is a plain str, not a torch.device instance."""
        ret = torch.cpu.current_device()
        self.assertIs(type(ret), str)
        self.assertNotIsInstance(ret, torch.device)

    def test_stable_across_tensor_work(self):
        """CPU tensor work does not change the reported device."""
        _ = torch.randn(4).sum()
        self.assertEqual(torch.cpu.current_device(), "cpu")

    def test_extra_arguments_rejected(self):
        """current_device() is zero-argument: extra args raise TypeError."""
        with self.assertRaises(TypeError):
            torch.cpu.current_device(0)


if __name__ == "__main__":
    run_tests()
