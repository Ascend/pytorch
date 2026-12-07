# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.get_float32_matmul_precision 接口功能正确性
API 名称：torch.get_float32_matmul_precision
API 签名：torch.get_float32_matmul_precision() -> str

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 无入参 | 未覆盖（无入参） |
| 枚举选项 | 返回值域 highest/high/medium、set 后逐值 roundtrip | 已覆盖：test_returns_valid_precision |
|  |  | test_each_valid_precision_roundtrips |
| 参数类型 | 无入参 | 未覆盖（无入参） |
| 传参与不传参 | 无参数 | 未覆盖（无参数） |
| 等价类/边界值 | 默认值与 set 后 roundtrip、返回类型为 str、连续读取稳定 | 已覆盖：test_returns_str, test_roundtrip_after_set |
|  |  | test_repeated_getter_is_stable |
| 正常传参场景 | 返回当前精度字符串、反映最后一次设置 | 已覆盖：test_roundtrip_after_set/test_getter_reflects_last_setting |
| 异常传参场景 | set 端非法取值（含大小写错误）告警且不改动当前值 | 已覆盖：test_invalid_value_is_ignored, test_unknown_value_warns_with_message |
|  |  | test_case_sensitive_value_rejected |
| 混合设备类型 | 无 Tensor 输入 | 未覆盖（不适用） |

未覆盖项及原因：
- 本 API 无入参、不接收 Tensor，参数与混合设备维度不适用。
- 异常传参场景：getter 无入参；setter 端非法取值仅告警并保持原值（已覆盖该路径）。
- 本 API 仅读取全局配置字符串，不产生浮点输出，故不做跨设备数值对照；
  全局状态在 tearDown 中还原。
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

_VALID = ('highest', 'high', 'medium')


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class Testget_float32_matmul_precision(TestCase):
    """Test cases for torch.get_float32_matmul_precision (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self._saved = torch.get_float32_matmul_precision()

    def tearDown(self):
        try:
            torch.set_float32_matmul_precision(self._saved)
        finally:
            super().tearDown()

    def test_returns_valid_precision(self):
        """The query yields one of the documented precision strings."""
        self.assertIn(torch.get_float32_matmul_precision(), _VALID)

    def test_roundtrip_after_set(self):
        """The getter reflects the most recently set precision."""
        torch.set_float32_matmul_precision('medium')
        self.assertEqual(torch.get_float32_matmul_precision(), 'medium')
        torch.set_float32_matmul_precision('high')
        self.assertEqual(torch.get_float32_matmul_precision(), 'high')

    def test_returns_str(self):
        """The getter returns a Python str."""
        self.assertIsInstance(torch.get_float32_matmul_precision(), str)

    def test_each_valid_precision_roundtrips(self):
        """Every documented precision value round-trips through the setter."""
        for value in _VALID:
            torch.set_float32_matmul_precision(value)
            self.assertEqual(torch.get_float32_matmul_precision(), value)

    def test_invalid_value_is_ignored(self):
        """An unknown precision warns and leaves the previous value unchanged."""
        torch.set_float32_matmul_precision('high')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            torch.set_float32_matmul_precision('not-a-precision')
        self.assertEqual(torch.get_float32_matmul_precision(), 'high')

    def test_unknown_value_warns_with_message(self):
        """An unknown precision emits exactly one UserWarning naming the valid set."""
        torch.set_float32_matmul_precision('highest')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            returned = torch.set_float32_matmul_precision('not-valid')
        self.assertIsNone(returned)
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, UserWarning)
        self.assertIn("is not one of 'highest', 'high', or 'medium'", str(caught[0].message))

    def test_case_sensitive_value_rejected(self):
        """The precision strings are case sensitive; 'Highest' is rejected."""
        torch.set_float32_matmul_precision('medium')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            torch.set_float32_matmul_precision('Highest')
        self.assertEqual(len(caught), 1)
        self.assertEqual(torch.get_float32_matmul_precision(), 'medium')

    def test_getter_reflects_last_setting(self):
        """Only the most recent successful setting is reported."""
        torch.set_float32_matmul_precision('high')
        torch.set_float32_matmul_precision('medium')
        self.assertEqual(torch.get_float32_matmul_precision(), 'medium')
        self.assertNotEqual(torch.get_float32_matmul_precision(), 'high')

    def test_repeated_getter_is_stable(self):
        """Repeated reads do not change the stored value."""
        torch.set_float32_matmul_precision('high')
        first = torch.get_float32_matmul_precision()
        second = torch.get_float32_matmul_precision()
        self.assertEqual(first, second)
        self.assertEqual(first, 'high')


if __name__ == "__main__":
    run_tests()
