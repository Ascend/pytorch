# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.is_anomaly_check_nan_enabled 接口功能正确性
API 名称：torch.is_anomaly_check_nan_enabled
API 签名：torch.is_anomaly_check_nan_enabled() -> bool

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 无入参 | 未覆盖（无入参） |
| 枚举选项 | 无枚举参数 | 未覆盖（无该类参数） |
| 参数类型 | 无入参 | 未覆盖（无入参） |
| 传参与不传参 | 无参数 | 未覆盖（无参数） |
| 正常传参场景 | 无参调用返回真实 bool | 已覆盖：test_returns_bool |
| 正常传参场景 | set_detect_anomaly(check_nan=True) 下为 True | 已覆盖：test_true_when_anomaly_with_check_nan |
| 正常传参场景 | check_nan=False 时返回 False | 已覆盖：test_false_when_check_nan_disabled |
| 等价类/边界值 | detect_anomaly() 默认 check_nan=True | 已覆盖：test_detect_anomaly_defaults_check_nan_true |
| 等价类/边界值 | set_detect_anomaly(True) 默认 check_nan=True | 已覆盖：test_set_detect_anomaly_default_check_nan_true |
| 等价类/边界值 | 模式关闭时 check_nan 仍独立取值 | 已覆盖：test_direct_setter_reflects_check_nan |
| 等价类/边界值 | 三级嵌套逐层还原 | 已覆盖：test_nested_three_level_restore |
| 副作用验证 | 上下文退出还原既有状态 | 已覆盖：test_restored_after_context |
| 副作用验证 | 嵌套上下文还原外层状态 | 已覆盖：test_nested_context_restores_outer_check_nan |
| 异常传参场景 | 传入多余实参被拒 | 已覆盖：test_extra_argument_rejected |
| 混合设备类型 | 无 Tensor 输入 | 未覆盖（不适用） |

未覆盖项及原因：
- 本 API 无入参、不接收 Tensor，参数与混合设备维度不适用。
- 本 API 仅查询全局 NaN 检查开关，不产生浮点输出，故不做跨设备数值对照；
  开关由 set_anomaly_enabled / set_detect_anomaly 维护，退出上下文后自动还原并做断言。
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
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class Testis_anomaly_check_nan_enabled(TestCase):
    """Test cases for torch.is_anomaly_check_nan_enabled (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        # Snapshot the global anomaly state so tearDown can restore it.
        self._prev_enabled = torch.is_anomaly_enabled()
        self._prev_check_nan = torch.is_anomaly_check_nan_enabled()

    def tearDown(self):
        try:
            torch.set_anomaly_enabled(self._prev_enabled, self._prev_check_nan)
        finally:
            super().tearDown()

    def test_returns_bool(self):
        """The query yields a real bool."""
        self.assertIsInstance(torch.is_anomaly_check_nan_enabled(), bool)

    def test_true_when_anomaly_with_check_nan(self):
        """Enabling anomaly detection with check_nan keeps the flag True."""
        with torch.autograd.set_detect_anomaly(True):
            self.assertTrue(torch.is_anomaly_check_nan_enabled())

    def test_false_when_check_nan_disabled(self):
        """Disabling check_nan inside the context flips the flag to False."""
        with torch.autograd.set_detect_anomaly(True, check_nan=False):
            self.assertFalse(torch.is_anomaly_check_nan_enabled())

    def test_restored_after_context(self):
        """The flag returns to its prior value after the context exits."""
        prior = torch.is_anomaly_check_nan_enabled()
        with torch.autograd.set_detect_anomaly(True, check_nan=not prior):
            pass
        self.assertEqual(torch.is_anomaly_check_nan_enabled(), prior)

    def test_nested_context_restores_outer_check_nan(self):
        """A nested context restores the outer check_nan state on exit."""
        with torch.autograd.set_detect_anomaly(True, check_nan=False):
            self.assertFalse(torch.is_anomaly_check_nan_enabled())
            with torch.autograd.set_detect_anomaly(True, check_nan=True):
                self.assertTrue(torch.is_anomaly_check_nan_enabled())
            self.assertFalse(torch.is_anomaly_check_nan_enabled())

    def test_detect_anomaly_defaults_check_nan_true(self):
        """detect_anomaly() defaults check_nan to True."""
        with torch.autograd.detect_anomaly():
            self.assertTrue(torch.is_anomaly_check_nan_enabled())

    def test_set_detect_anomaly_default_check_nan_true(self):
        """set_detect_anomaly(mode) omitting check_nan keeps it True."""
        with torch.autograd.set_detect_anomaly(True):
            self.assertTrue(torch.is_anomaly_check_nan_enabled())

    def test_direct_setter_reflects_check_nan(self):
        """check_nan is tracked independently of the enabled mode.

        A wrong implementation that aliases check_nan to the enabled flag would
        fail at least one of the four (enabled, check_nan) combinations below.
        """
        torch.set_anomaly_enabled(False, False)
        self.assertFalse(torch.is_anomaly_enabled())
        self.assertFalse(torch.is_anomaly_check_nan_enabled())
        torch.set_anomaly_enabled(False, True)
        self.assertFalse(torch.is_anomaly_enabled())
        self.assertTrue(torch.is_anomaly_check_nan_enabled())
        torch.set_anomaly_enabled(True, False)
        self.assertTrue(torch.is_anomaly_enabled())
        self.assertFalse(torch.is_anomaly_check_nan_enabled())
        torch.set_anomaly_enabled(True, True)
        self.assertTrue(torch.is_anomaly_enabled())
        self.assertTrue(torch.is_anomaly_check_nan_enabled())

    def test_nested_three_level_restore(self):
        """Each nesting level restores the check_nan state of its direct parent."""
        with torch.autograd.set_detect_anomaly(True, check_nan=True):
            self.assertTrue(torch.is_anomaly_check_nan_enabled())
            with torch.autograd.set_detect_anomaly(True, check_nan=False):
                self.assertFalse(torch.is_anomaly_check_nan_enabled())
                with torch.autograd.set_detect_anomaly(True, check_nan=True):
                    self.assertTrue(torch.is_anomaly_check_nan_enabled())
                self.assertFalse(torch.is_anomaly_check_nan_enabled())
            self.assertTrue(torch.is_anomaly_check_nan_enabled())

    def test_extra_argument_rejected(self):
        """The no-argument query rejects a positional argument."""
        with self.assertRaises(TypeError):
            torch.is_anomaly_check_nan_enabled(True)


if __name__ == "__main__":
    run_tests()
