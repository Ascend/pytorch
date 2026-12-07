# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.get_autocast_cpu_dtype 接口功能正确性
API 名称：torch.get_autocast_cpu_dtype
API 签名：torch.get_autocast_cpu_dtype() -> torch.dtype

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 无入参 | 未覆盖（无入参） |
| 枚举选项 | 无枚举参数 | 未覆盖（无该类参数） |
| 参数类型 | 无入参 | 未覆盖（无入参） |
| 传参与不传参 | 无参数；带参调用报 TypeError | 已覆盖：test_no_argument_raises |
| 等价类/边界值 | 默认 bfloat16、roundtrip、float32、现代 setter 反映 | 已覆盖：见下三轮 |
| 正常传参场景 | 返回 CPU autocast 的 torch.dtype | 已覆盖：test_returns_torch_dtype |
| 异常传参场景 | 传入多余参数报 TypeError | 已覆盖：test_no_argument_raises |
| 弃用告警 | 旧 API 触发 DeprecationWarning | 已覆盖：test_emits_deprecation_warning |
| 全局状态隔离 | 设置 cuda dtype 不影响 CPU getter | 已覆盖：test_isolation_from_gpu_dtype |
| 混合设备类型 | 无 Tensor 输入 | 未覆盖（不适用） |

等价类/边界值明细（均返回 torch.dtype）：test_default_is_bfloat16（默认 bfloat16）、
test_roundtrip_after_set（float16/bfloat16 roundtrip）、test_reflects_float32_setting（float32）、
test_reflects_generic_setter（现代 setter 写入后被旧 getter 读回）、
test_matches_generic_get_autocast_dtype（与 get_autocast_dtype('cpu') 一致）。

未覆盖项及原因：
- 本 API 无入参、不接收 Tensor，参数与混合设备维度不适用。
- 异常传参场景：仅「传入多余参数」这一条稳定异常路径（TypeError），已覆盖。
- 本 API 面向 CPU autocast 配置（B 类硬件感知工具），NPU/CUDA 路径由 set_autocast_gpu_dtype
  与 set_autocast_enabled 覆盖，故本文件不做跨设备数值对照；所涉全局状态在 tearDown 中还原。
"""
import os
import unittest
import warnings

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
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class Testget_autocast_cpu_dtype(TestCase):
    """Test cases for torch.get_autocast_cpu_dtype (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self._saved_cpu_dtype = torch.get_autocast_dtype('cpu')
        self._saved_cuda_dtype = torch.get_autocast_dtype('cuda')

    def tearDown(self):
        try:
            torch.set_autocast_dtype('cpu', self._saved_cpu_dtype)
            torch.set_autocast_dtype('cuda', self._saved_cuda_dtype)
        finally:
            super().tearDown()

    def test_default_is_bfloat16(self):
        """The default CPU autocast dtype is bfloat16."""
        self.assertEqual(torch.get_autocast_cpu_dtype(), torch.bfloat16)

    def test_returns_torch_dtype(self):
        """The getter returns a torch.dtype instance."""
        self.assertIsInstance(torch.get_autocast_cpu_dtype(), torch.dtype)

    def test_roundtrip_after_set(self):
        """After changing the CPU dtype the getter reflects the new value."""
        torch.set_autocast_cpu_dtype(torch.float16)
        self.assertEqual(torch.get_autocast_cpu_dtype(), torch.float16)
        torch.set_autocast_cpu_dtype(torch.bfloat16)
        self.assertEqual(torch.get_autocast_cpu_dtype(), torch.bfloat16)

    def test_matches_generic_get_autocast_dtype(self):
        """The CPU-specific getter agrees with the generic device-keyed getter."""
        self.assertEqual(torch.get_autocast_cpu_dtype(), torch.get_autocast_dtype('cpu'))

    def test_reflects_float32_setting(self):
        """A float32 CPU autocast dtype is reflected back by the getter."""
        torch.set_autocast_cpu_dtype(torch.float32)
        self.assertEqual(torch.get_autocast_cpu_dtype(), torch.float32)

    def test_reflects_generic_setter(self):
        """The modern set_autocast_dtype('cpu', ...) is observable via the legacy getter."""
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                torch.set_autocast_dtype('cpu', dtype)
                self.assertEqual(torch.get_autocast_cpu_dtype(), dtype)

    def test_emits_deprecation_warning(self):
        """The legacy getter is deprecated and emits a DeprecationWarning."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.get_autocast_cpu_dtype()
        messages = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
        self.assertTrue(messages, "expected a DeprecationWarning from the legacy getter")
        self.assertIn("deprecated", messages[0].lower())

    def test_no_argument_raises(self):
        """The getter accepts no arguments; passing one raises TypeError."""
        with self.assertRaises(TypeError):
            torch.get_autocast_cpu_dtype('cpu')

    def test_isolation_from_gpu_dtype(self):
        """Changing the CUDA autocast dtype does not alter the CPU autocast dtype."""
        cpu_before = torch.get_autocast_cpu_dtype()
        saved_cuda = torch.get_autocast_dtype('cuda')
        other_cuda = torch.bfloat16 if saved_cuda != torch.bfloat16 else torch.float16
        torch.set_autocast_dtype('cuda', other_cuda)
        self.assertEqual(torch.get_autocast_cpu_dtype(), cpu_before)


if __name__ == "__main__":
    run_tests()
