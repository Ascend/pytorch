# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unify_refinements.convert_eq 接口功能正确性
API 名称：torch.fx.experimental.unify_refinements.convert_eq
API 签名：convert_eq(list_of_eq) -> tuple[tuple[typing.Any, ...], tuple[typing.Any, ...]]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空图、空约束或无依赖状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX Graph/Node、类型对象及对应接口参数 |
| 传参与不传参 | list_of_eq 为必传参数 |
| 等价类/边界值 | 已覆盖：空等式和重复 lhs；容器两侧；一次性输入；等式方向和输入保持 |
| 正常传参场景 | 已覆盖：等式左右两侧按原顺序分离 |
| 异常传参场景 | 不适用：有效图和元数据输入 |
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

from torch.fx.tensor_type import TensorType
from torch.fx.experimental.graph_gradual_typechecker import Equality
from torch.fx.experimental.unification.variable import Var
from torch.fx.experimental.unify_refinements import convert_eq


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_lhs_rhs_are_separated_in_original_order(self):
        first, second = Var("first"), Var("second")
        equations = [Equality(first, 3), Equality(second, TensorType((2, 4)))]
        self.assertEqual(convert_eq(equations), ((first, second), (3, TensorType((2, 4)))))
        self.assertEqual(len(equations), 2)

    def test_empty_equation_sequence(self):
        self.assertEqual(convert_eq([]), ((), ()))

    def test_repeated_left_hand_sides_preserve_order(self):
        variable = Var("repeated")
        self.assertEqual(convert_eq([Equality(variable, 2), Equality(variable, 3)]),
                         ((variable, variable), (2, 3)))

    def test_container_valued_sides_keep_their_structure(self):
        from torch.fx.experimental.unify_refinements import convert_eq as target
        left, right = [1, 2], (3, 4)
        result = target([Equality(left, right)])
        self.assertEqual(result, (([1, 2],), ((3, 4),)))
        self.assertIs(result[0][0], left)

    def test_equations_can_be_supplied_as_a_single_pass_iterator(self):
        from torch.fx.experimental.unify_refinements import convert_eq as target
        equations = iter([Equality(1, 2), Equality(3, 4)])
        self.assertEqual(target(equations), ((1, 3), (2, 4)))
        self.assertEqual(list(equations), [])

    def test_conversion_does_not_swap_or_mutate_equation_sides(self):
        from torch.fx.experimental.unify_refinements import convert_eq as target
        variable = Var("side")
        equation = Equality(3, variable)
        self.assertEqual(target([equation]), ((3,), (variable,)))
        self.assertEqual((equation.lhs, equation.rhs), (3, variable))


if __name__ == "__main__":
    run_tests()
