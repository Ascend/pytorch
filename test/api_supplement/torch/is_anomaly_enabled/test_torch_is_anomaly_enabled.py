# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.is_anomaly_enabled 接口功能正确性
API 名称：torch.is_anomaly_enabled
API 签名：torch.is_anomaly_enabled() -> bool

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 无入参 | 未覆盖（无入参） |
| 枚举选项 | 无枚举参数 | 未覆盖（无该类参数） |
| 参数类型 | 无入参 | 未覆盖（无入参） |
| 传参与不传参 | 无参数 | 未覆盖（无参数） |
| 正常传参场景 | 无参调用返回真实 bool | 已覆盖：test_returns_bool |
| 正常传参场景 | set_detect_anomaly(True) 内为 True | 已覆盖：test_true_inside_context |
| 正常传参场景 | set_detect_anomaly(False) 内为 False | 已覆盖：test_false_inside_disabled_context |
| 等价类/边界值 | detect_anomaly() 启用异常检测 | 已覆盖：test_detect_anomaly_context_enables |
| 等价类/边界值 | 直接 setter 打开/关闭即时反映 | 已覆盖：test_set_anomaly_enabled_direct_toggle |
| 等价类/边界值 | enabled 与 check_nan 相互独立 | 已覆盖：test_enabled_independent_of_check_nan |
| 等价类/边界值 | 嵌套上下文还原外层状态 | 已覆盖：test_nested_context_restores_outer_state |
| 正常传参场景 | 启用状态下真实 backward 正常执行 | 已覆盖：test_enabled_mode_allows_normal_backward |
| 副作用验证 | 上下文退出还原既有状态 | 已覆盖：test_restored_after_context |
| 异常传参场景 | 传入多余实参被拒 | 已覆盖：test_no_arguments_rejected |
| 混合设备类型 | 无 Tensor 输入 | 未覆盖（不适用） |

未覆盖项及原因：
- 本 API 无入参、不接收 Tensor，参数与混合设备维度不适用。
- 本 API 仅查询全局异常检测开关，不产生浮点输出，故不做跨设备数值对照；
  backward 用例只断言梯度存在与开关状态，不比对具体数值。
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
class Testis_anomaly_enabled(TestCase):
    """Test cases for torch.is_anomaly_enabled (NPU/CUDA portable)."""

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
        self.assertIsInstance(torch.is_anomaly_enabled(), bool)

    def test_true_inside_context(self):
        """Inside set_detect_anomaly(True) the query reports True."""
        with torch.autograd.set_detect_anomaly(True):
            self.assertTrue(torch.is_anomaly_enabled())

    def test_restored_after_context(self):
        """The flag returns to its prior value after the context exits."""
        prior = torch.is_anomaly_enabled()
        with torch.autograd.set_detect_anomaly(not prior):
            self.assertEqual(torch.is_anomaly_enabled(), not prior)
        self.assertEqual(torch.is_anomaly_enabled(), prior)

    def test_false_inside_disabled_context(self):
        """Inside set_detect_anomaly(False) the query reports False."""
        with torch.autograd.set_detect_anomaly(False):
            self.assertFalse(torch.is_anomaly_enabled())

    def test_nested_context_restores_outer_state(self):
        """A nested disabled context restores the outer enabled state on exit."""
        with torch.autograd.set_detect_anomaly(True):
            self.assertTrue(torch.is_anomaly_enabled())
            with torch.autograd.set_detect_anomaly(False):
                self.assertFalse(torch.is_anomaly_enabled())
            self.assertTrue(torch.is_anomaly_enabled())

    def test_detect_anomaly_context_enables(self):
        """The default detect_anomaly() context turns the flag on."""
        self.assertFalse(torch.is_anomaly_enabled())
        with torch.autograd.detect_anomaly():
            self.assertTrue(torch.is_anomaly_enabled())

    def test_set_anomaly_enabled_direct_toggle(self):
        """The direct setter toggles the flag on and off without a context."""
        torch.set_anomaly_enabled(True)
        self.assertTrue(torch.is_anomaly_enabled())
        torch.set_anomaly_enabled(False)
        self.assertFalse(torch.is_anomaly_enabled())

    def test_enabled_independent_of_check_nan(self):
        """The enabled flag is independent of the check_nan flag.

        A wrong implementation coupling the two flags would fail one of the
        assertions below.
        """
        torch.set_anomaly_enabled(True, False)
        self.assertTrue(torch.is_anomaly_enabled())
        self.assertFalse(torch.is_anomaly_check_nan_enabled())
        torch.set_anomaly_enabled(False, True)
        self.assertFalse(torch.is_anomaly_enabled())
        self.assertTrue(torch.is_anomaly_check_nan_enabled())

    def test_enabled_mode_allows_normal_backward(self):
        """Enabling anomaly detection does not break a real backward pass."""
        x = torch.randn(4, requires_grad=True)
        with torch.autograd.set_detect_anomaly(True):
            self.assertTrue(torch.is_anomaly_enabled())
            y = (x * x).sum()
            y.backward()
        self.assertIsNotNone(x.grad)
        torch.testing.assert_close(x.grad, 2.0 * x.detach())

    def test_no_arguments_rejected(self):
        """The no-argument query rejects a positional argument."""
        with self.assertRaises(TypeError):
            torch.is_anomaly_enabled(1)


if __name__ == "__main__":
    run_tests()
