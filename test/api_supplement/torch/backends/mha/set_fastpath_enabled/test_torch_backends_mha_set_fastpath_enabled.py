# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.mha.set_fastpath_enabled 接口功能正确性
API 名称：torch.backends.mha.set_fastpath_enabled
API 签名：set_fastpath_enabled(value: bool) -> None
          （torch/backends/mha/__init__.py:22，写模块级全局 _is_fastpath_enabled；
            源码对 value 不做类型校验，原样保存）

覆盖维度表：
| 覆盖维度     | 说明                                          | 覆盖情况                                        |
|--------------|-----------------------------------------------|-------------------------------------------------|
| 空/非空      | value=None 亦被原样保存（源码无类型校验）     | 已覆盖（stores_value_verbatim）                 |
| 枚举选项     | 开关取值仅 True/False 两态                    | 已覆盖（set_false/true_read_back_restore）      |
| 参数类型     | value 为必填位置参数，缺参抛 TypeError        | 已覆盖（missing_argument_raises_type_error）    |
| 传参与不传参 | 传参设置形态；缺参为异常形态                  | 已覆盖（set_*、missing_argument_*）             |
| 等价类/边界  | bool 等价类两个取值各自设置并读回             | 已覆盖（set_false/true_read_back_restore）      |
| 正常传参     | 设置新值→读取一致→还原后读取原值三段          | 已覆盖（set_false/true_read_back_restore）      |
| 异常传参     | 缺参抛 TypeError；返回值恒为 None             | 已覆盖（missing_argument_*、returns_none）      |
| 混合设备类型 | 纯 Python 全局开关，与设备无关                | 不适用                                          |

未覆盖项及原因：
- 未覆盖：fastpath 关闭后 nn.functional.MHA/TransformerEncoder 是否实际
  回退到 Python 路径。该行为依赖模块前向执行，属下游算子行为而非本
  开关接口契约，不做伪对照。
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
class TestMhaSetFastpathEnabled(TestCase):
    """Test cases for torch.backends.mha.set_fastpath_enabled."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_set_false_read_back_restore(self):
        """Setting False must be readable via get_fastpath_enabled, then restore."""
        old = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.backends.mha.set_fastpath_enabled(False)
            self.assertIs(torch.backends.mha.get_fastpath_enabled(), False)
        finally:
            torch.backends.mha.set_fastpath_enabled(old)
        self.assertIs(torch.backends.mha.get_fastpath_enabled(), old)

    def test_set_true_read_back_restore(self):
        """Setting True must be readable via get_fastpath_enabled, then restore."""
        old = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.backends.mha.set_fastpath_enabled(True)
            self.assertIs(torch.backends.mha.get_fastpath_enabled(), True)
        finally:
            torch.backends.mha.set_fastpath_enabled(old)
        self.assertIs(torch.backends.mha.get_fastpath_enabled(), old)

    def test_returns_none(self):
        """The setter returns None."""
        old = torch.backends.mha.get_fastpath_enabled()
        try:
            self.assertIsNone(torch.backends.mha.set_fastpath_enabled(False))
        finally:
            torch.backends.mha.set_fastpath_enabled(old)

    def test_stores_value_verbatim(self):
        """The source performs no type validation; the value is stored as-is."""
        old = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.backends.mha.set_fastpath_enabled(None)
            self.assertIsNone(torch.backends.mha.get_fastpath_enabled())
        finally:
            torch.backends.mha.set_fastpath_enabled(old)

    def test_missing_argument_raises_type_error(self):
        """value is a required positional argument."""
        with self.assertRaises(TypeError):
            torch.backends.mha.set_fastpath_enabled()


if __name__ == "__main__":
    run_tests()
