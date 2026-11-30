# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.variable.VariableMeta.mro 的结构契约
API 名称：torch.autograd.variable.VariableMeta.mro
API 签名：mro() -> list[type]（继承自 type，VariableMeta 未覆写）

源码契约（torch v2.15.0 torch/autograd/variable.py:9-14；
torch/csrc/autograd/python_legacy_variable.cpp:113-153）：
- VariableMeta 只定义 __instancecheck__，mro() 为 type 原生实现；
- VariableMeta.mro() == [VariableMeta, type, object]（基类只有 type）；
- Variable 的 MRO 为 [Variable, torch._C._LegacyVariableBase, object]（C 层
  THPLegacyVariableType 未设 tp_base，ready 后基类为 object）——即 Variable
  在 Python MRO 上不是 torch.Tensor 子类，别名语义仅由元类 __instancecheck__
  提供。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | MRO 列表非空且首尾元素确定             | 已覆盖（variable_meta_mro_exact、  |
|              |                                        | variable_mro_structure）           |
| 枚举选项     | 无枚举入参                             | 不适用                             |
| 参数类型     | 返回类型为 list                        | 已覆盖（mro_returns_list）         |
| 传参与不传参 | 无参方法                               | 已覆盖（各用例）                   |
| 等价类/边界  | 元类自身 MRO 与其实例类（Variable）MRO | 已覆盖（两组精确/结构断言对照）    |
|              | 两类对象                               |                                    |
| 正常传参     | mro() 与 __mro__ 一致（一致性与源码    | 已覆盖（mro_matches_dunder_mro）   |
|              | 精确序列）                             |                                    |
| 异常传参     | 无定义异常路径                         | 不适用                             |
| 混合设备类型 | MRO 结构与设备无关                     | 不适用                             |

未覆盖项及原因：
- 未覆盖：mro 自定义覆写路径（type_mro_modified 相关引擎行为）——VariableMeta
  未覆写 mro（源码可证），无该路径可构造。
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
    # TestCase. This file only checks class-hierarchy structure, so the
    # fallback is safe.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401

from torch.autograd.variable import Variable, VariableMeta


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestVariableMetaMro(TestCase):
    """MRO structure contracts of VariableMeta and its instance Variable."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_mro_not_overridden(self):
        """VariableMeta does not override mro: it inherits type's native
        implementation (source defines only __instancecheck__)."""
        self.assertNotIn("mro", VariableMeta.__dict__)
        self.assertIn("__instancecheck__", VariableMeta.__dict__)

    def test_mro_returns_list(self):
        """mro() returns a list for both the metaclass and its instance
        class."""
        # On this build, VariableMeta.mro resolves to the UNBOUND type.mro
        # (metaclass attribute access), so the explicit-form call is used.
        self.assertIsInstance(type.mro(VariableMeta), list)
        self.assertIsInstance(Variable.mro(), list)

    def test_variable_meta_mro_exact(self):
        """VariableMeta.mro() is exactly [VariableMeta, type, object] (its
        only base is type)."""
        # Explicit unbound form: VariableMeta.mro resolves to the unbound
        # type.mro on this build (see test_mro_returns_list).
        mro = type.mro(VariableMeta)
        self.assertEqual(len(mro), 3)
        self.assertIs(mro[0], VariableMeta)
        self.assertIs(mro[1], type)
        self.assertIs(mro[2], object)

    def test_variable_mro_structure(self):
        """Variable.mro() is exactly [Variable, torch._C._LegacyVariableBase,
        object]; torch.Tensor is NOT on the MRO — the Tensor alias semantics
        come only from the metaclass __instancecheck__."""
        mro = Variable.mro()
        self.assertEqual(len(mro), 3)
        self.assertIs(mro[0], Variable)
        self.assertIs(mro[1], torch._C._LegacyVariableBase)
        self.assertIs(mro[2], object)
        self.assertNotIn(torch.Tensor, mro)

    def test_mro_matches_dunder_mro(self):
        """mro() agrees with the cached __mro__ tuple for both classes."""
        # Explicit unbound form for the metaclass (see test_mro_returns_list).
        self.assertEqual(tuple(type.mro(VariableMeta)), VariableMeta.__mro__)
        self.assertEqual(tuple(Variable.mro()), Variable.__mro__)


if __name__ == "__main__":
    run_tests()
