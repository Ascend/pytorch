# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.set_autocast_cpu_dtype 接口功能正确性
API 名称：torch.set_autocast_cpu_dtype
API 签名：torch.set_autocast_cpu_dtype(dtype) -> None

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | dtype 为必填，传 None 报 TypeError | 已覆盖：test_none_dtype_raises |
| 枚举选项 | float16/bfloat16/float32 三种合法 dtype | 已覆盖：见下 |
| 参数类型 | dtype 必须为 torch.dtype，非 dtype 报 TypeError | 已覆盖：test_invalid_dtype_raises/test_int_dtype_raises |
| 传参与不传参 | dtype 必填；缺参/多参分别报 TypeError | 已覆盖：test_missing_argument_raises/test_extra_argument_raises |
| 等价类/边界值 | 设置后旧 getter 与现代 getter 均立即反映 | 已覆盖：见下 |
| 正常传参场景 | 设置成功且返回 None | 已覆盖：test_returns_none |
| 异常传参场景 | 非 dtype 报 TypeError | 已覆盖：test_invalid_dtype_raises |
| 弃用告警 | 旧 API 触发 DeprecationWarning | 已覆盖：test_emits_deprecation_warning |
| 全局状态隔离 | 设置 CPU dtype 不影响 CUDA dtype | 已覆盖：test_does_not_affect_gpu_dtype |
| 混合设备类型 | 无 Tensor 输入 | 未覆盖（不适用） |

枚举/等价类明细：test_set_float16_then_get（float16）、test_set_bfloat16_then_get（bfloat16）、
test_float32_roundtrip（float32）、test_sets_generic_getter（旧 setter 写入被现代 getter 读回）、
test_getter_returns_torch_dtype（读回值为 torch.dtype）。

未覆盖项及原因：
- 本 API 只接收 dtype、不接收 Tensor，混合设备维度不适用。
- 本 API 面向 CPU autocast 配置，NPU/CUDA 路径由 set_autocast_gpu_dtype 覆盖，
  故本文件不做跨设备数值对照；所涉全局状态在 tearDown 中还原。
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
class Testset_autocast_cpu_dtype(TestCase):
    """Test cases for torch.set_autocast_cpu_dtype (NPU/CUDA portable)."""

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

    def test_returns_none(self):
        """The setter returns None."""
        self.assertIsNone(torch.set_autocast_cpu_dtype(torch.bfloat16))

    def test_set_float16_then_get(self):
        """Setting float16 is reflected by the getter."""
        torch.set_autocast_cpu_dtype(torch.float16)
        self.assertEqual(torch.get_autocast_cpu_dtype(), torch.float16)

    def test_set_bfloat16_then_get(self):
        """Setting bfloat16 is reflected by the getter."""
        torch.set_autocast_cpu_dtype(torch.float16)
        torch.set_autocast_cpu_dtype(torch.bfloat16)
        self.assertEqual(torch.get_autocast_cpu_dtype(), torch.bfloat16)

    def test_getter_returns_torch_dtype(self):
        """The CPU autocast getter returns a torch.dtype value."""
        self.assertIsInstance(torch.get_autocast_cpu_dtype(), torch.dtype)

    def test_float32_roundtrip(self):
        """A float32 CPU autocast dtype is accepted and read back."""
        torch.set_autocast_cpu_dtype(torch.float32)
        self.assertEqual(torch.get_autocast_cpu_dtype(), torch.float32)

    def test_sets_generic_getter(self):
        """The legacy setter is observable via the modern device-keyed getter."""
        torch.set_autocast_cpu_dtype(torch.float16)
        self.assertEqual(torch.get_autocast_dtype('cpu'), torch.float16)

    def test_invalid_dtype_raises(self):
        """A non-dtype argument is rejected with TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_cpu_dtype('float16')

    def test_int_dtype_raises(self):
        """An integer dtype argument is rejected with TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_cpu_dtype(1)

    def test_none_dtype_raises(self):
        """A None dtype argument is rejected with TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_cpu_dtype(None)

    def test_missing_argument_raises(self):
        """Calling the setter without arguments raises TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_cpu_dtype()

    def test_extra_argument_raises(self):
        """Passing more than one argument raises TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_cpu_dtype(torch.float16, torch.bfloat16)

    def test_emits_deprecation_warning(self):
        """The legacy setter is deprecated and emits a DeprecationWarning."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.set_autocast_cpu_dtype(torch.bfloat16)
        messages = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
        self.assertTrue(messages, "expected a DeprecationWarning from the legacy setter")
        self.assertIn("deprecated", messages[0].lower())

    def test_does_not_affect_gpu_dtype(self):
        """Setting the CPU dtype does not alter the CUDA autocast dtype."""
        cuda_before = torch.get_autocast_dtype('cuda')
        other_cpu = torch.float16 if self._saved_cpu_dtype != torch.float16 else torch.bfloat16
        torch.set_autocast_cpu_dtype(other_cpu)
        self.assertEqual(torch.get_autocast_dtype('cuda'), cuda_before)


if __name__ == "__main__":
    run_tests()
