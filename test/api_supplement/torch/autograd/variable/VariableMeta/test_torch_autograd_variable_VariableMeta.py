# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.variable.VariableMeta 类的元类身份与 instancecheck 契约
API 名称：torch.autograd.variable.VariableMeta
API 签名：class VariableMeta(type)：def __instancecheck__(cls, other) -> isinstance(other, torch.Tensor)

源码契约（torch v2.15.0 torch/autograd/variable.py:9-11）：
- VariableMeta 是 type 的直接子类，只覆写 __instancecheck__：任何以它为元类
  的类，isinstance 判定都委托给 isinstance(other, torch.Tensor)；
- Variable 是它的唯一具名实例（type(Variable) is VariableMeta）。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义                             | 不适用                             |
| 枚举选项     | 判定结果 True/False 两态               | 已覆盖（instancecheck_override 两  |
|              |                                        | 类对象逐个断言）                   |
| 参数类型     | __instancecheck__ 覆写存在于类 __dict__| 已覆盖（instancecheck_override_   |
|              | （非继承）                             | defined_in_dict）                  |
| 传参与不传参 | 无参方法（判定由被检对象决定）         | 已覆盖（各判定用例）               |
| 等价类/边界  | Tensor 子类（Parameter）与非张量边界   | 已覆盖（instancecheck_override）   |
| 正常传参     | 元类身份：type(Variable) is VariableMeta | 已覆盖（is_variable_metaclass）   |
| 异常传参     | 判定对任意对象均返回 bool，无异常路径  | 不适用                             |
| 混合设备类型 | 元类判定与设备无关                     | 不适用                             |

未覆盖项及原因：
- 未覆盖：__subclasscheck__ 未覆写的负例已并入 instancecheck 用例
  （issubclass(torch.Tensor, Variable) 为 False），不单列。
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
    # TestCase. This file only checks metaclass structure and isinstance
    # semantics on plain torch objects, so the fallback is safe.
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
class TestVariableMeta(TestCase):
    """Metaclass identity and __instancecheck__ delegation contracts."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_is_type_subclass(self):
        """VariableMeta is a direct subclass of type."""
        self.assertIsInstance(VariableMeta, type)
        self.assertTrue(issubclass(VariableMeta, type))
        self.assertEqual(VariableMeta.__name__, "VariableMeta")
        self.assertEqual(VariableMeta.__module__, "torch.autograd.variable")

    def test_is_variable_metaclass(self):
        """Variable is constructed by VariableMeta."""
        self.assertIs(type(Variable), VariableMeta)

    def test_instancecheck_override_defined_in_dict(self):
        """The override lives in VariableMeta.__dict__ itself (not inherited
        from type)."""
        self.assertIn("__instancecheck__", VariableMeta.__dict__)

    def test_instancecheck_override_semantics(self):
        """isinstance(x, Variable) is True exactly for torch.Tensor objects
        (including Tensor subclasses), False otherwise — and it matches
        isinstance(x, torch.Tensor) for every probed object."""
        true_cases = [
            torch.ones(2),
            torch.zeros(3, 3),
            torch.nn.Parameter(torch.randn(2)),
        ]
        for obj in true_cases:
            self.assertIs(isinstance(obj, Variable), True)
            self.assertIs(isinstance(obj, Variable), isinstance(obj, torch.Tensor))
        false_cases = [None, 42, 1.5, "tensor", [1, 2], {"a": 1}]
        for obj in false_cases:
            self.assertIs(isinstance(obj, Variable), False)
            self.assertIs(isinstance(obj, Variable), isinstance(obj, torch.Tensor))

    def test_override_applies_to_any_class_with_metaclass(self):
        """The __instancecheck__ applies to every class built with this
        metaclass, not just Variable."""
        AliasCls = VariableMeta("TensorAlias", (), {})
        self.assertIs(type(AliasCls), VariableMeta)
        self.assertIs(isinstance(torch.ones(2), AliasCls), True)
        self.assertIs(isinstance(42, AliasCls), False)

    def test_subclasscheck_not_overridden(self):
        """Only __instancecheck__ is overridden: subclass checks follow normal
        rules (torch.Tensor is not a subclass of Variable)."""
        self.assertNotIn("__subclasscheck__", VariableMeta.__dict__)
        self.assertIs(issubclass(torch.Tensor, Variable), False)
        self.assertIs(issubclass(Variable, torch.Tensor), False)

    def test_meta_construction_preserves_type_semantics(self):
        """Classes built through the metaclass keep normal type semantics
        (name, module, bases) apart from the instance check."""
        class ThroughMeta(metaclass=VariableMeta):
            pass

        self.assertEqual(ThroughMeta.__name__, "ThroughMeta")
        self.assertIs(type(ThroughMeta), VariableMeta)
        self.assertIs(isinstance(torch.randn(3), ThroughMeta), True)


if __name__ == "__main__":
    run_tests()
