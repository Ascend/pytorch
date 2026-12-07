# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.SymIntSymbolicContext 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.SymIntSymbolicContext
API 签名：SymIntSymbolicContext(constraint)

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空上下文、默认集合或 None 字段 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际符号键、Source、枚举策略和对应数据记录 |
| 传参与不传参 | constraint 为必传参数 |
| 等价类/边界值 | 已覆盖：相等/不同约束和冻结字段；宽松约束类型；独立替换；缺失必需参数 |
| 正常传参场景 | 已覆盖：约束对象和 None 绑定 |
| 异常传参场景 | 已覆盖：FrozenInstanceError、TypeError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
"""
import os
import unittest

import torch

RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
DEVICE_NAME = None
if RUN_FLAG:
    try:
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "torch_npu":
            raise
    else:
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    if DEVICE_NAME is None and torch.cuda.is_available():
        DEVICE_NAME = "cuda"

if DEVICE_NAME == "npu":
    from torch_npu.testing.testcase import TestCase, run_tests
else:
    from unittest import TestCase

    def run_tests():
        unittest.main()

from torch.fx.experimental.symbolic_shapes import SymIntSymbolicContext
from dataclasses import FrozenInstanceError
from torch.utils._sympy.value_ranges import ValueRanges
from torch.fx.experimental.symbolic_shapes import StrictMinMaxConstraint


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_context_binds_constraint(self):
        constraint = StrictMinMaxConstraint(False, ValueRanges(2, 8))
        context = SymIntSymbolicContext(constraint)
        self.assertIs(context.constraint, constraint)

    def test_none_is_a_valid_constraint(self):
        self.assertIsNone(SymIntSymbolicContext(None).constraint)

    def test_equality_compares_constraints(self):
        first = SymIntSymbolicContext(StrictMinMaxConstraint(False, ValueRanges(2, 8)))
        same = SymIntSymbolicContext(StrictMinMaxConstraint(False, ValueRanges(2, 8)))
        changed = SymIntSymbolicContext(StrictMinMaxConstraint(False, ValueRanges(3, 8)))
        self.assertEqual(first, same)
        self.assertNotEqual(first, changed)

    def test_context_is_frozen(self):
        first = SymIntSymbolicContext(StrictMinMaxConstraint(False, ValueRanges(2, 8)))
        with self.assertRaises(FrozenInstanceError):
            first.constraint = None

    def test_relaxed_constraint_can_be_bound_to_a_symbolic_integer_context(self):
        from torch.fx.experimental.symbolic_shapes import RelaxedUnspecConstraint
        constraint = RelaxedUnspecConstraint(warn_only=True)
        record = SymIntSymbolicContext(constraint=constraint)
        self.assertIs(record.constraint, constraint)
        self.assertTrue(record.constraint.warn_only)

    def test_replacement_creates_an_independent_constraint_binding(self):
        from dataclasses import replace
        left = SymIntSymbolicContext(None)
        constraint = StrictMinMaxConstraint(False, ValueRanges(2, 8))
        right = replace(left, constraint=constraint)
        self.assertIsNone(left.constraint)
        self.assertIs(right.constraint, constraint)

    def test_missing_constraint_argument_is_rejected(self):
        with self.assertRaises(TypeError):
            SymIntSymbolicContext()


if __name__ == "__main__":
    run_tests()
