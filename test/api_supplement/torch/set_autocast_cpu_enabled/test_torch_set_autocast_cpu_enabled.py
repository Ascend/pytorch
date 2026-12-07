# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.set_autocast_cpu_enabled 接口功能正确性
API 名称：torch.set_autocast_cpu_enabled
API 签名：torch.set_autocast_cpu_enabled(enabled) -> None

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | enabled 为必填，传 None 报 TypeError | 已覆盖：test_none_enabled_raises |
| 枚举选项 | True/False 两个取值 | 已覆盖：test_enable_then_query_true/test_disable_then_query_false |
| 参数类型 | 必须为 bool，非 bool 报 TypeError | 已覆盖：test_str_enabled_raises/test_int_enabled_raises |
| 传参与不传参 | enabled 必填；缺参报 TypeError | 已覆盖：test_missing_argument_raises |
| 等价类/边界值 | 开关切换可被旧/现代查询读到，查询返回 bool | 已覆盖：见下 |
| 正常传参场景 | 设置成功且返回 None | 已覆盖：test_returns_none |
| 异常传参场景 | 非 bool 报 TypeError | 已覆盖：test_str_enabled_raises |
| 弃用告警 | 旧 API 触发 DeprecationWarning | 已覆盖：test_emits_deprecation_warning |
| 全局状态隔离 | 设置 CPU 开关不影响其他设备开关 | 已覆盖：test_does_not_affect_other_device_flag |
| 混合设备类型 | 无 Tensor 输入 | 未覆盖（不适用） |

等价类/边界值明细：test_enable_then_query_true、test_disable_then_query_false、test_toggle_roundtrip
（旧查询 is_autocast_cpu_enabled 反映末次写入）、test_query_returns_bool（返回 bool）、
test_reflected_by_generic_query（现代查询 is_autocast_enabled('cpu') 反映）。

未覆盖项及原因：
- 本 API 只接收布尔值、不接收 Tensor，混合设备维度不适用。
- 本 API 面向 CPU autocast 开关，NPU/CUDA 路径由 set_autocast_enabled 覆盖；
  所涉全局状态在 tearDown 中还原。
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
class Testset_autocast_cpu_enabled(TestCase):
    """Test cases for torch.set_autocast_cpu_enabled (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self._saved_cpu = torch.is_autocast_enabled('cpu')
        self._saved_cuda = torch.is_autocast_enabled('cuda')

    def tearDown(self):
        try:
            torch.set_autocast_enabled('cpu', self._saved_cpu)
            torch.set_autocast_enabled('cuda', self._saved_cuda)
        finally:
            super().tearDown()

    def test_returns_none(self):
        """The setter returns None."""
        self.assertIsNone(torch.set_autocast_cpu_enabled(True))

    def test_enable_then_query_true(self):
        """Enabling CPU autocast makes the query return True."""
        torch.set_autocast_cpu_enabled(True)
        self.assertTrue(torch.is_autocast_cpu_enabled())

    def test_disable_then_query_false(self):
        """Disabling CPU autocast makes the query return False."""
        torch.set_autocast_cpu_enabled(True)
        torch.set_autocast_cpu_enabled(False)
        self.assertFalse(torch.is_autocast_cpu_enabled())

    def test_query_returns_bool(self):
        """The CPU autocast query returns a Python bool."""
        self.assertIsInstance(torch.is_autocast_cpu_enabled(), bool)

    def test_toggle_roundtrip(self):
        """The flag tracks the last set value."""
        torch.set_autocast_cpu_enabled(False)
        self.assertFalse(torch.is_autocast_cpu_enabled())
        torch.set_autocast_cpu_enabled(True)
        self.assertTrue(torch.is_autocast_cpu_enabled())

    def test_reflected_by_generic_query(self):
        """The legacy setter is observable via is_autocast_enabled('cpu')."""
        torch.set_autocast_cpu_enabled(True)
        self.assertTrue(torch.is_autocast_enabled('cpu'))
        torch.set_autocast_cpu_enabled(False)
        self.assertFalse(torch.is_autocast_enabled('cpu'))

    def test_str_enabled_raises(self):
        """A string argument is rejected with TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_cpu_enabled('yes')

    def test_int_enabled_raises(self):
        """An integer argument is rejected with TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_cpu_enabled(1)

    def test_none_enabled_raises(self):
        """A None argument is rejected with TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_cpu_enabled(None)

    def test_missing_argument_raises(self):
        """Calling the setter without arguments raises TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_cpu_enabled()

    def test_emits_deprecation_warning(self):
        """The legacy setter is deprecated and emits a DeprecationWarning."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.set_autocast_cpu_enabled(True)
        messages = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
        self.assertTrue(messages, "expected a DeprecationWarning from the legacy setter")
        self.assertIn("deprecated", messages[0].lower())

    def test_does_not_affect_other_device_flag(self):
        """Setting the CPU flag does not alter the CUDA autocast flag."""
        cuda_before = torch.is_autocast_enabled('cuda')
        new_cpu = not self._saved_cpu
        torch.set_autocast_cpu_enabled(new_cpu)
        self.assertEqual(torch.is_autocast_enabled('cuda'), cuda_before)


if __name__ == "__main__":
    run_tests()
